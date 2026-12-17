"""Overlap model initialization with scene setup, then join before navigation."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time

from .common import write_json


class ModelStartup:
    def __init__(self, enabled, report):
        self.enabled = enabled
        self.report = report
        self.executor = self.future = None
        self.started = self.finished = None
        self.failure = None
        self.reported = False

    def start(self, initialize):
        if self.started is not None:
            raise RuntimeError('Model startup already began; join it before creating another controller')
        self.started = time.perf_counter()

        def load():
            try:
                return initialize()
            except BaseException as exc:
                self.failure = exc
                raise
            finally:
                self.finished = time.perf_counter()

        if self.enabled:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='native-model-startup')
            self.future = self.executor.submit(load)
        else:
            load()

    def wait(self):
        """Propagate startup errors; never proceed with a partially initialized model."""
        if self.started is None:
            raise RuntimeError('Model startup has not begun; call controller.start() before binding its environment')
        barrier = time.perf_counter()
        failed = True
        try:
            if self.future is not None:
                self.future.result()
            elif self.failure is not None:
                raise self.failure
            failed = False
        finally:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                self.executor = None
            if not self.reported:
                load_s = self.finished - self.started
                write_json(self.report, dict(parallel=self.enabled, status='error' if failed else 'ready',
                    model_initialization_s=load_s,
                    overlapped_setup_s=min(load_s, max(0., barrier - self.started)) if self.enabled else 0.,
                    remaining_wait_s=max(0., self.finished - barrier),
                    barrier='environment_bound; no observation or control before model reset completes'))
                self.reported = True
