"""Synchronization shared by the application's DirectML sessions."""

import threading

# Concurrent DirectML session initialization/inference can crash inside ONNX Runtime.
INFERENCE_LOCK = threading.Lock()
