# -*- coding: utf-8 -*-
"""
Created on Tue Jan 12 16:40:32 2016

@author: Erin
"""
import numpy as np
from pebble import ProcessPool
from concurrent.futures import TimeoutError
import psutil
import os

_memory_log_count = 0
MEMORY_LOG_INTERVAL = 10000


class Model(object):

    def __init__(self, likelihood, sampled_parameters, timeout):
        self.likelihood = likelihood
        if type(sampled_parameters) is list:
            self.sampled_parameters = sampled_parameters
        else:
            self.sampled_parameters = [sampled_parameters]
        self.timeout = timeout

    def total_logp(self, q0):
        prior_logp = 0
        var_start = 0
        for param in self.sampled_parameters:
            var_end = param.dsize + var_start
            try:
                prior_logp += param.prior(q0[var_start:var_end])
            except IndexError:
                # raised if q0 is a single scalar
                prior_logp += param.prior(q0)
            var_start += param.dsize

        # Evaluate logp(s)
        with ProcessPool(max_workers=1) as pool:
            future = pool.schedule(self.likelihood, [q0], timeout=self.timeout)
            try:
                loglike = future.result()
            except TimeoutError:
                loglike = -np.inf
                print("TimeoutError", flush=True)
            except Exception as error:
                print(f"Likelihood worker raised {type(error).__name__}: {error}", flush=True)
                raise

        # Monitor memory usage periodically
        global _memory_log_count
        _memory_log_count += 1
        if _memory_log_count == 1 or _memory_log_count % MEMORY_LOG_INTERVAL == 0:
            rss_mb = psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
            print(f"Memory usage: PID={os.getpid()}, evaluations={_memory_log_count}, RSS={rss_mb:.2f} MB", flush=True)

        return prior_logp, loglike
