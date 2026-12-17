"""Keep UE observation transport failures outside the algorithm failure domain."""
from contextlib import contextmanager
from queue import Empty


class UEObservationError(RuntimeError):
    """A camera RPC failed; the published bounded runtime retry may handle it."""


def caused_by(error, kinds):
    seen=set()
    while error is not None and id(error) not in seen:
        if isinstance(error,kinds):return error
        seen.add(id(error));error=error.__cause__ or error.__context__
    return None


@contextmanager
def observation_transport(*, image_io=False):
    """Mark UE transport failures; image-file I/O is opt-in at capture only."""
    try:yield
    except Exception as exc:
        # The released Gym vbatch adapter wraps recv_data_q timeouts as
        # RuntimeError from queue.Empty, rather than TimeoutError.
        kinds=(ConnectionError,TimeoutError,Empty)
        if image_io:kinds+=(OSError,)
        transport=caused_by(exc,kinds)
        if transport is None:raise
        raise UEObservationError(f'UE observation transport failed ({type(transport).__name__}): {exc}') from exc


def install(runner):
    original=runner.EvaluatedController
    algorithm_failure=runner.AlgorithmFailure

    def translate(error):
        transport=caused_by(error,UEObservationError)
        if transport is not None:
            # A fresh exception preserves an acyclic cause chain.
            raise UEObservationError(str(transport)) from error

    class Controller(original):
        def __getattr__(self,name):
            try:value=super().__getattr__(name)
            except algorithm_failure as exc:
                translate(exc);raise
            if not callable(value):return value
            def call(*args,**kwargs):
                try:return value(*args,**kwargs)
                except algorithm_failure as exc:
                    translate(exc);raise
            return call

    runner.EvaluatedController=Controller
