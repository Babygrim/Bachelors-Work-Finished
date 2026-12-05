import ast
import unittest
from pathlib import Path

import cv2
import numpy as np

from core.application_modules import shared
from core.config import constants
from core.processing.upscaling.sizing import output_plan
from core.services import realtime_video
from core.services.upscalers import constants as upscaler_constants


ROOT = Path(__file__).resolve().parents[1]


class ConstantsTests(unittest.TestCase):
    def test_existing_imports_and_preview_formats_remain_usable(self):
        self.assertIs(shared.SLIDER_DEFAULTS, constants.SLIDER_DEFAULTS)
        self.assertIs(upscaler_constants.AMD_VIDEO_SR_MODEL, constants.AMD_VIDEO_SR_MODEL)
        self.assertIs(realtime_video.FRAME_FORMATS, constants.FRAME_FORMATS)
        self.assertIn(realtime_video.DEFAULT_FRAME_FORMAT, realtime_video.FRAME_FORMATS)
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        for extension, options, _ in realtime_video.FRAME_FORMATS.values():
            success, data = cv2.imencode(extension, frame, options)
            self.assertTrue(success)
            self.assertEqual(cv2.imdecode(data, cv2.IMREAD_COLOR).shape, frame.shape)
        self.assertEqual(output_plan((640, 360), 1080), (4, (1920, 1080)))

    def test_backend_named_constants_are_centralized_and_sorted(self):
        central_path = ROOT / "core" / "config" / "constants.py"
        central = ast.parse(central_path.read_text(encoding="utf-8"))
        names = [
            node.targets[0].id
            for node in central.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ]
        self.assertEqual(names[0], "ROOT_DIR")
        self.assertEqual(names[1:], sorted(names[1:]))
        runtime_state = {
            (r"models\onnx_runtime.py", "INFERENCE_LOCK"),
            (r"services\image_worker.py", "_CONTEXT"),
            (r"services\upscalers\frame_cache.py", "_CACHE_REGISTRY"),
            (r"services\upscalers\frame_cache.py", "_CACHE_REGISTRY_LOCK"),
        }
        for path in (ROOT / "core").rglob("*.py"):
            if path == central_path:
                continue
            relative = str(path.relative_to(ROOT / "core"))
            tree = ast.parse(path.read_text(encoding="utf-8"))
            central_imports = {
                alias.asname or alias.name
                for node in tree.body
                if isinstance(node, ast.ImportFrom) and node.module == "core.config.constants"
                for alias in node.names
            }
            for node in tree.body:
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if not isinstance(target, ast.Name):
                        continue
                    name = target.id
                    if name.startswith("__") or not name.strip("_").isupper():
                        continue
                    self.assertIn((relative, name), runtime_state)
            for cls in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
                for node in cls.body:
                    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                        continue
                    target = node.targets[0]
                    if not isinstance(target, ast.Name) or target.id.startswith("__"):
                        continue
                    if target.id.strip("_").isupper():
                        self.assertIsInstance(node.value, ast.Name)
                        self.assertIn(node.value.id, central_imports)


if __name__ == "__main__":
    unittest.main()
