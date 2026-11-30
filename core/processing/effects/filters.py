"""Image effects and filters - denoising, deblurring, inversion."""

import numpy as np
import cv2
from PIL import Image, ImageOps
from skimage.restoration import richardson_lucy
from skimage.util import img_as_float, img_as_ubyte

from core.processing.noise import estimate_noise_sigma
from core.services.opencl_device import opencl_available


def invert_colors(image):
    """Invert image colors."""
    try:
        r, g, b, a = image.split()
        rgb_image = Image.merge("RGB", (r, g, b))
        inverted_rgb = ImageOps.invert(rgb_image)
        return Image.merge("RGBA", (*inverted_rgb.split(), a))
    except ValueError:
        return ImageOps.invert(image)


# Calibrated on scikit-image's astronaut/coffee/chelsea photos with Gaussian noise of std 2..30:
# a bilateral filter whose colour sigma is 3.5x the estimated noise beat OpenCV's NL-means at every
# level (by 1-4 dB) and is ~30x faster.
_BILATERAL_DIAMETER = 9
_BILATERAL_COLOR_PER_SIGMA = 3.5
_BILATERAL_SPACE_SIGMA = 5


def denoise_image(input_image, progress_bar_queue):
    """Edge-preserving denoise with strength matched to the image's estimated noise level."""
    rgb = np.array(input_image.convert("RGB"))
    sigma = estimate_noise_sigma(rgb)
    # OpenCL: ~6x faster than the CPU on a 12 MP image (65 vs 397 ms on Intel UHD).
    source = cv2.UMat(rgb) if opencl_available() else rgb
    denoised = cv2.bilateralFilter(
        source, _BILATERAL_DIAMETER, _BILATERAL_COLOR_PER_SIGMA * sigma, _BILATERAL_SPACE_SIGMA
    )
    return Image.fromarray(denoised.get() if isinstance(denoised, cv2.UMat) else denoised)


def motion_blur_psf(length=15, angle=0):
    """Generate motion blur point-spread function."""
    psf = np.zeros((length, length))
    center = length // 2
    x = np.linspace(-center, center, length)
    y = np.tan(np.deg2rad(angle)) * x
    for i in range(length):
        xi = int(round(center + x[i]))
        yi = int(round(center + y[i]))
        if 0 <= xi < length and 0 <= yi < length:
            psf[yi, xi] = 1
    psf /= psf.sum()
    return psf


def estimate_psf_from_edges(image_gray, kernel_size=15):
    """Estimate blur kernel from image edges."""
    edges = cv2.Canny(image_gray, 50, 150)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, 100)
    if lines is not None:
        angle = np.mean([line[0][1] for line in lines])
        angle_deg = np.rad2deg(angle)
    else:
        angle_deg = 0
    return motion_blur_psf(kernel_size, angle_deg)


def deblur_image(image_pil, progress_bar_queue, kernel_size=15):
    """Deblur image using Richardson-Lucy deconvolution."""
    iterations = 1
    img_rgb = np.array(image_pil.convert("RGB"))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    psf = estimate_psf_from_edges(gray, kernel_size=int(kernel_size))

    img = img_as_float(img_rgb)
    deconvolved = np.zeros_like(img)
    for c in range(3):
        deconvolved[:, :, c] = richardson_lucy(img[:, :, c], psf, num_iter=iterations, clip=False)
    result = np.clip(deconvolved, 0, 1)
    return Image.fromarray(img_as_ubyte(result))
