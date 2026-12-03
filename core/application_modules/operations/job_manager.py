"""Photo jobs (restore, upscale), run in the long-lived image worker process."""

import threading
import time

from core.processing import resolution as img_resolution
from core.processing import restoration
from core.services.app_logging import log_event
from core.services.image_worker import ImageWorker
from core.services.time_estimator import estimate_total_time, format_time_estimate


def _restore_options(enhancement):
    """Restore-tab settings; upscaling runs them first while "Apply restoration" is on."""
    return {
        "restore_mode": enhancement.get("restore_mode", "off"),
        "restore_strength": enhancement.get("restore_strength", 50),
        "denoise_mode": enhancement.get("denoise_mode", "off"),
        "denoise_strength": enhancement.get("denoise_strength", 15),
        "face_restoration": bool(enhancement.get("face_restoration", False)),
    }


class JobManager:
    """Manages job operations within OperationsModule context."""

    def __init__(self, operations_module):
        """Initialize with reference to parent OperationsModule."""
        self.module = operations_module
        self.worker = ImageWorker()
        # Started with the app so its imports are done before the first job.
        self.worker.start()

    def start_operation(self, operation):
        """Start a photo operation.

        Args:
            operation: 'restore' (every Restore-tab step at the image's own size) or 'upscale'

        Returns:
            True if operation started successfully, False otherwise
        """
        with self.module._lock:
            entry = self.module._current()
            if (
                not entry
                or entry["image_loading"]
                or self.module._job["running"]
                # A cancelled job is marked finished at once but still replaces the worker.
                or (self.module._job_thread and self.module._job_thread.is_alive())
            ):
                return False
            if entry["kind"] == "video":
                return False

            options = entry["settings"]["enhancement"]
            restore = _restore_options(options)
            apply_restoration = bool(options.get("apply_restoration", True))
            if operation == "upscale" and not apply_restoration:
                restore.update(restore_mode="off", denoise_mode="off", face_restoration=False)
            log_details = {"operation": operation, **restore}
            if operation == "restore":
                if (
                    restore["restore_mode"] == "off"
                    and restore["denoise_mode"] == "off"
                    and not restore["face_restoration"]
                ):
                    self.module._message = {
                        "type": "error",
                        "text": "Turn on artifact removal, denoising or face restoration first.",
                    }
                    return False
                function = restoration.restore_image
                arguments = [
                    restore["restore_mode"],
                    restore["restore_strength"],
                    restore["denoise_mode"],
                    restore["denoise_strength"],
                    restore["face_restoration"],
                ]
            elif operation == "upscale":
                if not options["model"]:
                    self.module._message = {
                        "type": "error",
                        "text": "No ONNX model is available for this scale."
                    }
                    return False
                function = img_resolution.upscale_image
                arguments = [
                    options["keep_size"],
                    options["model"],
                    restore["face_restoration"],
                    options["factor"],
                    restore["restore_mode"],
                    restore["restore_strength"],
                    restore["denoise_mode"],
                    restore["denoise_strength"],
                ]
                log_details.update(
                    model=options["model"],
                    factor=options["factor"],
                    apply_restoration=apply_restoration,
                )
            else:
                return False

            image = self.module._apply_effects(entry["image"], entry["settings"])
            log_details["image_size"] = list(image.size)
            self.module._job = {
                "running": True,
                "progress": 0,
                "status": "Starting",
                "stage": "",
                "current": 0,
                "total": 0,
                "unit": "tile",
                "kind": operation,
                "error": None,
            }
            self.module._cancel_event = threading.Event()
            self.module._touch()
            self.module._job_thread = threading.Thread(
                target=self._process_operation,
                args=(function, image, arguments, self.module._cancel_event, log_details),
                daemon=True,
            )
            self.module._job_thread.start()
        return True

    def _show_progress(self, update, elapsed, stage_elapsed):
        """Mirror a worker progress update into the job state.

        Restore, denoise, upscale and faces each count from 0%, so the remaining time is
        extrapolated from the current stage alone. Until the stage reports progress there is
        nothing to extrapolate from, so the estimate fields are cleared (the UI then shows none).
        """
        percent = max(0, min(100, int(update.get("percent", 0))))
        stage_total = estimate_total_time(percent, stage_elapsed)
        estimate = dict.fromkeys(
            ("estimated_total_time", "estimated_remaining_time",
             "time_estimate_formatted", "time_remaining_formatted")
        )
        if stage_total is not None:
            remaining = max(0, stage_total - stage_elapsed)
            estimated_total = elapsed + remaining
            estimate.update(
                estimated_total_time=round(estimated_total, 1),
                estimated_remaining_time=round(remaining, 1),
                time_estimate_formatted=format_time_estimate(estimated_total),
                time_remaining_formatted=format_time_estimate(remaining),
            )
        with self.module._lock:
            if not self.module._job["running"]:
                return
            self.module._job.update(
                stage=str(update.get("stage", "")),
                current=int(update.get("current", 0)),
                total=int(update.get("total", 0)),
                unit=str(update.get("unit", "tile")),
                progress=percent,
                elapsed_time=round(elapsed, 1),
                **estimate,
            )

    def _process_operation(self, function, image, arguments, cancel_event, log_details=None):
        """Run a job in the image worker with progress tracking and time estimation.

        Args:
            function: Module-level image processing function (runs in the worker)
            image: Input image
            arguments: Function arguments after the image and the progress queue
            cancel_event: Event to signal cancellation
            log_details: Extra fields for the start/finish log events
        """
        start_time = time.time()
        log_details = log_details or {}
        outcome = "interrupted"
        error_text = None
        error_traceback = None
        log_event("image_operation_started", **log_details)

        try:
            job_id = self.worker.submit(function, image, arguments)
            with self.module._lock:
                self.module._process = self.worker.process
                self.module._job["status"] = "Processing"
            stage = None
            stage_start = start_time
            while not cancel_event.is_set():
                update = self.worker.progress(job_id, timeout=0.05)
                if update is not None:
                    now = time.time()
                    if not isinstance(update, dict):
                        update = {"percent": update}
                    if update.get("stage") != stage:
                        stage, stage_start = update.get("stage"), now
                    self._show_progress(update, now - start_time, now - stage_start)

                finished = self.worker.result(job_id, timeout=0.1)
                if finished is None:
                    continue
                succeeded, result = finished
                if not succeeded:
                    error_traceback = result["traceback"]
                    raise RuntimeError(result["error"])

                with self.module._lock:
                    # Cancelled after the worker finished: discard the result like any other cancel.
                    if cancel_event.is_set():
                        return
                    current = self.module._current()
                    name = current["name"] if current else "image"
                    extension = current["extension"] if current else "png"
                    kind = self.module._job.get("kind", "processing")
                    self.module._new_entry(result, name, extension)
                    self.module._job = {
                        "running": False,
                        "progress": 100,
                        "status": "Complete",
                        "kind": kind,
                        "error": None,
                    }
                outcome = "completed"
                return

        except Exception as error:
            # Cancelling terminates the worker, which can surface here as a missing result.
            if not cancel_event.is_set():
                outcome = "failed"
                error_text = str(error)
                with self.module._lock:
                    kind = self.module._job.get("kind", "processing")
                    self.module._job = {
                        "running": False,
                        "progress": 0,
                        "status": "Failed",
                        "kind": kind,
                        "error": error_text,
                    }
                    self.module._message = {"type": "error", "text": error_text}
                    self.module._touch()

        finally:
            if cancel_event.is_set() and outcome != "completed":
                outcome = "cancelled"
            finished = {
                **log_details,
                "outcome": outcome,
                "elapsed_seconds": round(time.time() - start_time, 2),
            }
            if error_text:
                finished["error"] = error_text
            if error_traceback:
                finished["traceback"] = error_traceback
            log_event("image_operation_finished", **finished)

            if outcome != "completed":
                # Terminated by the cancel, or possibly left without a DirectML device by the error.
                try:
                    self.worker.restart()
                except Exception as error:
                    log_event("image_worker_restart_failed", error=str(error))

            with self.module._lock:
                self.module._process = None
                if cancel_event.is_set():
                    self.module._job = {
                        "running": False,
                        "progress": 0,
                        "status": "Cancelled",
                        "error": None
                    }
                    self.module._touch()

    def cancel_operation(self):
        """Cancel the currently running operation.

        Returns:
            True if operation was cancelled, False if no operation running
        """
        with self.module._lock:
            if not self.module._job["running"] or not self.module._cancel_event:
                return False
            self.module._cancel_event.set()
            self.module._job["status"] = "Cancelled"
            self.module._job["stage"] = "cancel"
            self.module._job["running"] = False
            if self.module._process and self.module._process.is_alive():
                self.module._process.terminate()
            self.module._touch()
        log_event("operation_cancelled")
        return True

    def dismiss_job(self):
        """Dismiss job status.

        Returns:
            True
        """
        with self.module._lock:
            if not self.module._job["running"]:
                self.module._job = {
                    "running": False,
                    "progress": 0,
                    "status": "",
                    "error": None
                }
                self.module._touch()
        return True
