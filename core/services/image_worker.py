"""Long-lived process for photo operations (restore, upscale).

A process per job re-imported PyTorch, ONNX Runtime and OpenCV every time: ~5 s before the first
tile. This one starts with the app and runs one job at a time. It is replaced after a cancel (which
terminates it mid-job) and after a failure, because a DirectML error leaves the process without a
usable device (onnx_realesrganer._dml_worked).
"""

import gc
import importlib
import multiprocessing
import threading
import traceback
from queue import Empty

from core.config.constants import (
    IMAGE_WORKER_PARENT_POLL_SECONDS as _PARENT_POLL_SECONDS,
)

_CONTEXT = multiprocessing.get_context("spawn")


class _JobProgress:
    """The progress queue an operation writes to; tags every update with the job id."""

    def __init__(self, queue, job_id):
        self._queue = queue
        self._job_id = job_id

    def put(self, update):
        self._queue.put((self._job_id, update))


def _failure(error):
    """A failed outcome: the message for the user and the worker-side traceback for the log."""
    return False, {"error": str(error), "traceback": traceback.format_exc()}


def _serve(tasks, progress, results):
    try:
        for module in ("core.processing.restoration", "core.processing.upscaling"):
            importlib.import_module(module)
    except Exception as error:
        # Unpickling a job would fail the same way: report it as the next job's result (no job id).
        results.put((None, *_failure(error)))
        return
    parent = multiprocessing.parent_process()
    while True:
        try:
            task = tasks.get(timeout=_PARENT_POLL_SECONDS)
        except Empty:
            if parent is not None and not parent.is_alive():
                return
            continue
        if task is None:
            return
        job_id, function, image, arguments = task
        task = None
        try:
            outcome = (True, function(image, _JobProgress(progress, job_id), *arguments))
        except Exception as error:
            outcome = _failure(error)
        image = None
        results.put((job_id, *outcome))
        outcome = None
        # ONNX sessions and torch modules sit in reference cycles: free their memory before idling.
        gc.collect()


class ImageWorker:
    """Owns the worker process and its task, progress and result queues."""

    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        self._queues = ()
        self._job_id = 0

    @property
    def process(self):
        return self._process

    def start(self):
        """Start the worker unless it is running. Call early: its imports take seconds."""
        with self._lock:
            if self._process is not None and self._process.is_alive():
                return
            self._discard()
            # tasks, progress, results: the order of _serve's parameters.
            self._queues = tuple(_CONTEXT.Queue() for _ in range(3))
            self._process = _CONTEXT.Process(
                target=_serve, args=self._queues, name="image-worker", daemon=True
            )
            self._process.start()

    def stop(self):
        with self._lock:
            self._discard()

    def restart(self):
        self.stop()
        self.start()

    def _discard(self):
        if self._process is not None:
            if self._process.is_alive():
                self._process.terminate()
            self._process.join(timeout=5)
            self._process = None
        for queue in self._queues:
            # A terminated worker can leave a task unread: do not wait for the feeder thread at exit.
            queue.cancel_join_thread()
            queue.close()
        self._queues = ()

    def submit(self, function, image, arguments):
        """Queue `function(image, progress_queue, *arguments)`; returns the job id."""
        self.start()
        with self._lock:
            self._job_id += 1
            self._queues[0].put((self._job_id, function, image, tuple(arguments)))
            return self._job_id

    def progress(self, job_id, timeout):
        """Newest progress update of the job (waits up to `timeout` for one), or None."""
        queue = self._queues[1]
        latest = None
        try:
            tagged = queue.get(timeout=timeout)
            while True:
                if tagged[0] == job_id:
                    latest = tagged[1]
                tagged = queue.get_nowait()
        except Empty:
            return latest

    def result(self, job_id, timeout):
        """(succeeded, value) once the job is done, None while it runs; raises if the worker died.

        A failure's value is {"error": message, "traceback": worker traceback}.
        """
        queue = self._queues[2]
        while True:
            try:
                finished_id, succeeded, value = queue.get(timeout=timeout)
            except Empty:
                if self._process.is_alive():
                    return None
                try:
                    finished_id, succeeded, value = queue.get(timeout=1)
                except Empty:
                    raise RuntimeError(
                        f"Image process exited with code {self._process.exitcode} without a result."
                    ) from None
            # No id: the worker could not import the processing modules.
            if finished_id == job_id or finished_id is None:
                return succeeded, value
