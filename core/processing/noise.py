"""No-reference noise level estimation."""

import cv2
import numpy as np

from core.config.constants import (
    NOISE_KERNEL as _KERNEL,
    NOISE_SAMPLE_PIXELS as _SAMPLE_PIXELS,
)


def _channel_sigma(channel):
    response = cv2.filter2D(channel.astype(np.float32), -1, _KERNEL)[1:-1, 1:-1]
    step = max(1, int(np.sqrt(response.size / _SAMPLE_PIXELS)))
    return float(np.median(np.abs(response[::step, ::step]))) / (0.6745 * 6)


def estimate_noise_sigma(image):
    """Std (in 8-bit levels) of the white noise in a grayscale or colour image.

    Uses the median absolute kernel response, so edges and texture (a minority of pixels in
    most photos) barely bias the estimate. Colour images are measured per channel: converting to
    gray first would average independent channel noise and read about a third too low.
    """
    if image.ndim == 2:
        return _channel_sigma(image)
    return float(np.mean([_channel_sigma(image[:, :, c]) for c in range(image.shape[2])]))
