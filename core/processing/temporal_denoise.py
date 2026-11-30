"""Motion-compensated temporal denoising of video frames."""

import cv2
import numpy as np

from core.processing.noise import estimate_noise_sigma
from core.services.opencl_device import opencl_available

TEMPORAL_MODES = ("off", "light", "strong")
# Neighbour frames on each side, and how far (in multiples of the noise level) a neighbour pixel
# may differ from the centre frame before its weight falls off.
_MODE_PARAMS = {"light": (1, 2.5), "strong": (2, 4.0)}
# Compressed video measures low noise (the codec smooths grain into blotches that still flicker),
# so the falloff never uses less than this many 8-bit levels.
_MIN_SIGMA = 1.5
_SIGMA_SMOOTHING = 0.8
# Re-measured every this many frames (the estimate is smoothed anyway and costs a full-frame filter).
_SIGMA_INTERVAL = 10
_DIFF_WINDOW = (5, 5)
# Wider frames get optical flow at half resolution: ~3x faster, and noise hurts it less.
_FULL_RES_FLOW_MAX_WIDTH = 1280


class TemporalDenoiser:
    """Averages each frame with motion-aligned neighbours, down-weighting them where they disagree.

    Neighbours are aligned to the centre frame with DIS optical flow. Pixels the flow cannot
    explain (occlusions, scene cuts, fast motion) differ strongly from the centre and get ~zero
    weight, so moving content stays sharp while noise and compression flicker average out.

    Frames are pushed in display order; output lags `radius` frames behind until flush().
    With `use_gpu`, the per-pixel work and the optical flow run through OpenCV's OpenCL backend.
    """

    def __init__(self, mode, use_gpu=False):
        self.radius, self._falloff = _MODE_PARAMS[mode]
        self.gpu = bool(use_gpu) and opencl_available()
        self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._frames = []
        self._grays = []
        self._center = 0
        self._grid = None
        self._grid_size = None
        self._sigma = None
        self._filtered = 0
        self._lut = (None, None)

    def push(self, frame):
        """Add a BGR uint8 frame; return the frames whose whole window is now available."""
        height, width = frame.shape[:2]
        frame = cv2.UMat(frame) if self.gpu else frame
        self._frames.append(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if width > _FULL_RES_FLOW_MAX_WIDTH:
            gray = cv2.resize(gray, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        self._grays.append(gray)
        ready = []
        while self._center + self.radius < len(self._frames):
            ready.append(self._filter(self._center))
            self._center += 1
        drop = self._center - self.radius
        if drop > 0:
            del self._frames[:drop]
            del self._grays[:drop]
            self._center -= drop
        return ready

    def flush(self):
        """Return the remaining frames (filtered with the neighbours that exist)."""
        ready = [self._filter(index) for index in range(self._center, len(self._frames))]
        self._frames.clear()
        self._grays.clear()
        self._center = 0
        return ready

    def _weights_lut(self, tau):
        key = round(tau, 2)
        if self._lut[0] != key:
            levels = np.arange(256, dtype=np.float32)
            self._lut = (key, np.exp(-np.square(levels / tau)).astype(np.float32))
        return self._lut[1]

    def _aligned(self, index, other, size, flow_width):
        width, height = size
        flow = self._flow.calc(self._grays[index], self._grays[other], None)
        if flow_width != width:
            flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
            scale = width / flow_width
            flow = cv2.addWeighted(flow, scale, flow, 0.0, 0.0)
        return cv2.remap(
            self._frames[other],
            cv2.add(self._grid, flow),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def _filter(self, index):
        center = self._frames[index]
        array = center.get() if self.gpu else center
        height, width = array.shape[:2]
        if self._grid is None or self._grid_size != (width, height):
            xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
            grid = np.dstack((xs, ys))
            self._grid = cv2.UMat(grid) if self.gpu else grid
            self._grid_size = (width, height)
        if self._sigma is None or self._filtered % _SIGMA_INTERVAL == 0:
            sigma = estimate_noise_sigma(array)
            self._sigma = sigma if self._sigma is None else (
                _SIGMA_SMOOTHING * self._sigma + (1 - _SIGMA_SMOOTHING) * sigma
            )
        self._filtered += 1
        lut = self._weights_lut(self._falloff * max(self._sigma, _MIN_SIGMA))
        flow_width = width // 2 if width > _FULL_RES_FLOW_MAX_WIDTH else width

        # addWeighted(x, 1, x, 0) is the uint8 -> float32 conversion that also works on UMat.
        total = cv2.addWeighted(center, 1.0, center, 0.0, 0.0, dtype=cv2.CV_32F)
        weight_sum = None
        first = max(0, index - self.radius)
        last = min(len(self._frames), index + self.radius + 1)
        for other in range(first, last):
            if other == index:
                continue
            warped = self._aligned(index, other, (width, height), flow_width)
            diff = cv2.blur(cv2.cvtColor(cv2.absdiff(warped, center), cv2.COLOR_BGR2GRAY), _DIFF_WINDOW)
            weight = cv2.LUT(diff, lut)
            warped_f = cv2.addWeighted(warped, 1.0, warped, 0.0, 0.0, dtype=cv2.CV_32F)
            total = cv2.add(total, cv2.multiply(warped_f, cv2.merge((weight, weight, weight))))
            weight_sum = weight if weight_sum is None else cv2.add(weight_sum, weight)
        if weight_sum is None:
            return array
        weight_sum = cv2.add(weight_sum, 1.0)
        result = cv2.divide(total, cv2.merge((weight_sum, weight_sum, weight_sum)), dtype=cv2.CV_8U)
        return result.get() if self.gpu else result
