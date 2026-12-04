import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from core.application_modules.shared import SLIDER_DEFAULTS
from core.models.onnx_realesrganer import OnnxRealESRGANer
from core.processing.preview_effects import PreviewEffects


class PreviewInferenceLockTests(unittest.TestCase):
    def test_preview_waits_for_inflight_upscaling(self):
        for create_session in (False, True):
            with self.subTest(create_session=create_session):
                upscaling = threading.Event()
                release_upscaler = threading.Event()
                preview_started = threading.Event()
                preview_used_gpu = threading.Event()
                errors = []
                rgb = np.zeros((8, 8, 3), dtype=np.uint8)
                effects = {**SLIDER_DEFAULTS, "Inversion": False}

                def upscale_run(*args):
                    upscaling.set()
                    if not release_upscaler.wait(5):
                        raise TimeoutError("Test did not release the upscaler.")
                    return [rgb[None]]

                def preview_run(*args):
                    preview_used_gpu.set()
                    return [rgb[None]]

                def create_preview(*args, **kwargs):
                    preview_used_gpu.set()
                    return preview_session

                def capture_errors(fn):
                    try:
                        fn()
                    except Exception as error:
                        errors.append(error)

                upscaler = OnnxRealESRGANer.__new__(OnnxRealESRGANer)
                upscaler.session = Mock(run=upscale_run)
                upscaler._extra_inputs = {}
                slot = SimpleNamespace(binding=None, inp=rgb[None])
                preview_session = Mock(run=preview_run)
                preview_session.get_providers.return_value = ["DmlExecutionProvider"]
                preview = PreviewEffects()
                if not create_session:
                    preview._session = preview_session
                results = []

                def render_preview():
                    preview_started.set()
                    results.append(preview.apply(rgb, effects))

                sr_thread = threading.Thread(
                    target=capture_errors, args=(lambda: upscaler._infer(slot),)
                )
                preview_thread = threading.Thread(
                    target=capture_errors, args=(render_preview,)
                )
                with patch(
                    "core.processing.preview_effects.ort.InferenceSession",
                    side_effect=create_preview,
                ):
                    sr_thread.start()
                    try:
                        self.assertTrue(upscaling.wait(2))
                        preview_thread.start()
                        self.assertTrue(preview_started.wait(2))
                        self.assertFalse(preview_used_gpu.wait(0.1))
                    finally:
                        release_upscaler.set()
                        sr_thread.join(5)
                        if preview_thread.ident is not None:
                            preview_thread.join(5)
                self.assertFalse(sr_thread.is_alive())
                self.assertFalse(preview_thread.is_alive())
                self.assertEqual(errors, [])
                self.assertTrue(preview_used_gpu.is_set())
                self.assertEqual(len(results), 1)
                np.testing.assert_array_equal(results[0], rgb)


class PreviewGraphTests(unittest.TestCase):
    def test_graph_has_no_reduce_ops_and_matches_cpu(self):
        import onnx
        import onnxruntime as ort

        from core.processing.preview_effects import _build_effects_model, _scalar

        model = _build_effects_model()
        # A live DirectML session with a reduce op crashes once another DirectML session is freed.
        ops = {node.op_type for node in onnx.load_from_string(model).graph.node}
        self.assertFalse(ops & {"ReduceMean", "ReduceSum", "GlobalAveragePool"})

        rgb = np.random.default_rng(0).integers(0, 256, (90, 70, 3), dtype=np.uint8)
        params = {
            "brightness": _scalar(1.4), "color": _scalar(0.6), "contrast": _scalar(1.8),
            "sharpness": _scalar(1.5), "invert": _scalar(0.0),
        }
        session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
        mean = _scalar(PreviewEffects._contrast_mean(rgb, params))
        graph = session.run(None, {"frame": rgb[None], **params, "mean": mean})[0][0]
        cpu = PreviewEffects._apply_cpu(rgb, params)
        self.assertLessEqual(np.abs(graph.astype(int) - cpu.astype(int)).max(), 1)


if __name__ == "__main__":
    unittest.main()
