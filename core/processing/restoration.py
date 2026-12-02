"""Photo restoration at the source resolution: compression artifacts, then noise, then faces.

The Restore tab runs all three at 1x. Upscaling runs the first two before the upscaler, which
would otherwise sharpen JPEG blocking and noise into false detail; faces are restored there by
GFPGAN with the upscaler as its background upsampler.
"""

import cv2
import numpy as np
from PIL import Image

from core.progress import report_progress
from core.services.app_logging import log_event

# Below one 8-bit level FFDNet moves a photo by < 0.5 levels RMS and at most 0.2 dB closer to the
# clean image (measured with added noise; from sigma 1.24 on it gains 3 dB): not worth a pass.
_MIN_SIGMA = 1.0


def remove_artifacts(bgr, progress_queue, mode, strength):
    """FBCNN pass; auto mode predicts one strength for the whole image first."""
    from core.models.restorer import create_restorer, resolve_strength

    strength_input = resolve_strength(mode, strength, [bgr])
    log_event("image_artifact_removal", mode=mode, strength=round(strength_input, 3))
    restorer = create_restorer(strength_input, bgr.shape[1::-1])
    return restorer.enhance(bgr, progress_queue=progress_queue, progress_stage="restore")


def denoise(bgr, progress_queue, mode, strength):
    """FFDNet at the estimated (auto) or chosen noise level; bilateral filter without its weights."""
    from core.models.denoiser import create_denoiser, denoiser_model, noise_sigma
    from core.processing.effects.filters import bilateral_denoise

    sigma = noise_sigma(mode, strength, bgr)
    neural = denoiser_model() is not None
    if sigma < _MIN_SIGMA:
        log_event("image_denoise", mode=mode, sigma=round(sigma, 2), method="skipped")
        return bgr
    log_event(
        "image_denoise", mode=mode, sigma=round(sigma, 2), method="FFDNet" if neural else "bilateral"
    )
    if not neural:
        report_progress(progress_queue, "denoise", 0, 1, unit="pass")
        result = bilateral_denoise(bgr, sigma)
        report_progress(progress_queue, "denoise", 1, 1, unit="pass")
        return result
    return create_denoiser(sigma, bgr.shape[1::-1]).enhance(
        bgr, progress_queue=progress_queue, progress_stage="denoise"
    )


def restore_source(image, progress_queue, restore_mode="off", restore_strength=50,
                   denoise_mode="off", denoise_strength=15):
    """Artifact removal, then denoising (PIL image in, RGB PIL image out)."""
    if restore_mode == "off" and denoise_mode == "off":
        return image
    bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    if restore_mode != "off":
        bgr = remove_artifacts(bgr, progress_queue, restore_mode, restore_strength)
    if denoise_mode != "off":
        bgr = denoise(bgr, progress_queue, denoise_mode, denoise_strength)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def restore_image(input_image, progress_queue, restore_mode, restore_strength, denoise_mode,
                  denoise_strength, face_restoration):
    """The Restore tab's operation: every enabled step at the image's own size."""
    image = restore_source(
        input_image, progress_queue, restore_mode, restore_strength, denoise_mode, denoise_strength
    )
    if face_restoration:
        from core.models.gfpganer import GFPGANer

        report_progress(progress_queue, "faces", 0, 1, unit="pass")
        bgr = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        restored = GFPGANer(upscale=1, bg_upsampler=None, arch="clean").enhance(bgr)
        image = Image.fromarray(cv2.cvtColor(restored, cv2.COLOR_BGR2RGB))
        report_progress(progress_queue, "faces", 1, 1, unit="pass")
    return image
