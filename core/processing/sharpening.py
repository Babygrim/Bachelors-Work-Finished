"""Edge-aware unsharp mask shared by the video export and the real-time preview."""

import cv2

from core.config.constants import (
    REALTIME_VIDEO_SHARPEN_THRESHOLD as THRESHOLD,
    VIDEO_SHARPEN_MAX_AMOUNT as MAX_AMOUNT,
)


def sharpen_amount(strength):
    """Mask amount for the Restore-tab sharpening strength (0 = off)."""
    try:
        strength = int(strength or 0)
    except (TypeError, ValueError):
        return 0.0
    return max(0, min(100, strength)) / 100 * MAX_AMOUNT


def unsharp_mask(image, amount):
    """Sharpen a BGR or single-channel uint8 image; works on numpy arrays and cv2.UMat alike.

    The mask ramps in between THRESHOLD and twice that local contrast, so noise and faint
    compression block edges are not amplified.
    """
    if amount <= 0:
        return image
    pixels = cv2.addWeighted(image, 1.0, image, 0.0, 0.0, dtype=cv2.CV_32F)
    detail = cv2.subtract(pixels, cv2.GaussianBlur(pixels, (0, 0), 1.0))
    channels = cv2.split(cv2.absdiff(detail, (0.0, 0.0, 0.0, 0.0)))
    contrast = channels[0]
    for channel in channels[1:]:
        contrast = cv2.max(contrast, channel)
    gain = cv2.addWeighted(contrast, 1.0 / THRESHOLD, contrast, 0.0, -1.0)
    gain = cv2.min(cv2.max(gain, 0.0), 1.0)
    if len(channels) > 1:
        gain = cv2.merge([gain] * len(channels))
    boost = cv2.multiply(detail, gain, scale=amount)
    return cv2.add(pixels, boost, dtype=cv2.CV_8U)
