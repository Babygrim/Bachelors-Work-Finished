"""Application-wide backend constants, grouped by name and sorted alphabetically."""

import re
from pathlib import Path

import cv2
import numpy as np

# Resolve paths before the remaining constants that depend on ROOT_DIR.
ROOT_DIR = str(Path(__file__).resolve().parents[2])

AMD_VIDEO_SR_MODEL = "AMD VideoSR (AMF)"

# BT.601 full-range -> limited-range chroma (16..240), matching ffmpeg's bgr24 -> nv12.
AMF_CHROMA_LUT = np.clip(
    np.round(128 + (np.arange(256) - 128) * 224 / 255), 0, 255
).astype(np.uint8)

# Frames kept in flight in the AMF pipeline. Shallower depths idle the GPU between round trips
# and stall outright on 120+ fps sources; 6 sustains 60 fps 1080p output.
AMF_PIPELINE_DEPTH = 6

AMF_PREVIEW_BUFFER_SECONDS = 0.3

BACKEND_DIRECTML = "DirectML"

BACKEND_NCNN = "ncnn Vulkan"

BOOLEAN_KEYS = ("keep_size", "apply_restoration", "face_restoration", "realtime_apply_restoration")

DEFAULT_FRAME_FORMAT = "jpeg85"

# The widest tensor is 96 channels at half resolution, 24 values per input pixel (RRDBNet keeps 64
# at the output resolution): a 4K tile needs 0.4 GB in fp16, 0.8 GB in fp32.
DENOISER_MAX_TILE_PIXELS = 3840 * 2160

DENOISER_SIZE_MULTIPLE = 2

DENOISER_TILE = 1024

# Twelve 3x3 convolutions at half resolution see 24 px around every pixel.
DENOISER_TILE_PAD = 32

DENOISE_MODES = ("off", "auto", "manual")

FILTER_BILATERAL_COLOR_PER_SIGMA = 3.5

# Calibrated on scikit-image's astronaut/coffee/chelsea photos with Gaussian noise of std 2..30:
# a bilateral filter whose colour sigma is 3.5x the estimated noise beat OpenCV's NL-means at every
# level (by 1-4 dB) and is ~30x faster. FFDNet (core/models/denoiser.py) beats it by another
# 1.1-3.9 dB at std 5-40, so this is only the fallback when its weights are missing.
FILTER_BILATERAL_DIAMETER = 9

FILTER_BILATERAL_SPACE_SIGMA = 5

# How upscaled frames reach the interface over the multipart stream and the frame cache:
# (OpenCV extension, encoder parameters, MIME type). JPEG 85 is the default size/fidelity trade-off;
# PNG is lossless but several times larger and slower to encode.
FRAME_FORMATS = {
    "jpeg85": (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 85], "image/jpeg"),
    "jpeg95": (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95], "image/jpeg"),
    "png": (".png", [cv2.IMWRITE_PNG_COMPRESSION, 1], "image/png"),
}

GPU_REALTIME_SUFFIX = " (Real-ESRGAN GPU)"

# Hardware encoders run on the GPU's media engine, not the compute units the models use. Tried in
# order; the first one this FFmpeg build and driver can open is used.
# - Quick Sync (Intel iGPU, e.g. the i5-11400's UHD 730): on 1080p Real-ESRGAN output 3.6x faster
#   than the x264 settings, at higher PSNR (40.6 vs 39.1 dB) and ~10 % smaller files.
# - AMF (Radeon): constant QP close to what x264 CRF 16 settles on. On the RX 6700 XT
#   (scripts/benchmark_encoders.py, real 4K video) 40.0 fps vs 6.7 for the x264 settings above,
#   PSNR 41.9 vs 39.1 dB, 1.65x larger files (1080p: 130 vs 23.9 fps, 39.4 vs 37.2 dB, 1.8x).
# Both stop at the H.264 level 5.2 frame limit (36864 macroblocks, e.g. 4096x2304): on the
# RX 6700 XT AMF fails to initialise for 4480x2520 and up, so larger frames go to libx264.
HARDWARE_ENCODERS = (
    ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryslow", "-global_quality", "16", "-pix_fmt", "nv12"]),
    ("h264_amf", ["-c:v", "h264_amf", "-usage", "transcoding", "-quality", "quality", "-rc", "cqp",
                  "-qp_i", "16", "-qp_p", "16", "-qp_b", "18", "-pix_fmt", "nv12"]),
)

IMAGE_TILE_OVERLAP = 32

IMAGE_TILE_SIZE = 384

# How often an idle worker checks that the app is still running.
IMAGE_WORKER_PARENT_POLL_SECONDS = 1.0

INPUT_NAME = "frame"

LOG_DIRECTORY = Path(ROOT_DIR, "app_logs")

# Up to 720p a frame is processed as one tile of fixed shape (2x compact: ~11 fps at 720p, 40+ fps
# at 360p); larger frames fall back to overlapping tiles and are much slower than real time.
MAX_GPU_FULL_FRAME_PIXELS = 1280 * 1024

# Manual noise levels (std in 8-bit levels); the network was trained on 0-75.
MAX_SIGMA = 50

MODEL_FACTORS = (2, 4, 8)

MODEL_INFO_BASELINE_MPX_PER_SECOND = 5.3

# Sustained fp16 throughput measured for realesr-general-v3 on an RX 6700 XT (input Mpx/s).
MODEL_INFO_BASELINE_PARAMS = 1_200_000

MODEL_INFO_BSD = "BSD-3-Clause"

# key: lowercase file name without scale prefix and precision suffix.
MODEL_INFO_CATALOG = {
    "realesr-general-v3": {
        "architecture": "SRVGGNetCompact (32 conv layers, 64 channels)",
        "used_for": "General real-world photos and video; fast, also removes noise and compression artefacts.",
        "trained_on": "Real-ESRGAN pipeline: high-resolution photo datasets degraded synthetically "
                      "(blur, noise, resize, JPEG/video compression).",
        "license": MODEL_INFO_BSD,
    },
    "realesr-animevideov3": {
        "architecture": "SRVGGNetCompact (16 conv layers, 64 channels)",
        "used_for": "Anime and cartoon video; very fast, built for per-frame video upscaling.",
        "trained_on": "Anime video frames degraded with the Real-ESRGAN synthetic pipeline.",
        "license": MODEL_INFO_BSD,
    },
    "realesrganv2-animevideo-xsx2": {
        "architecture": "SRVGGNetCompact (16 conv layers, 64 channels, 'xs' variant)",
        "used_for": "Anime and cartoon video at 2x; the lightest official Real-ESRGAN model.",
        "trained_on": "Anime video frames degraded with the Real-ESRGAN synthetic pipeline.",
        "license": MODEL_INFO_BSD,
    },
    "realesrgan_anime_6b": {
        "architecture": "RRDBNet (6 residual-in-residual dense blocks)",
        "used_for": "Anime illustrations and still frames; heavier but sharper than the video models.",
        "trained_on": "Anime images degraded with the Real-ESRGAN synthetic pipeline.",
        "license": MODEL_INFO_BSD,
    },
    "nomosuni-compact-otf-medium": {
        "architecture": "SRVGGNetCompact (16 conv layers, 64 channels)",
        "used_for": "Fast universal photo/video upscaling that also handles medium noise, blur and JPEG damage.",
        "trained_on": "Phhofm's Nomos-Uni dataset with Real-ESRGAN on-the-fly degradations (medium strength).",
        "license": "CC-BY-4.0",
    },
    "nomosuni-compact-multijpg": {
        "architecture": "SRVGGNetCompact (16 conv layers, 64 channels)",
        "used_for": "Fast universal upscaling of compressed (JPEG-like) sources; keeps more detail, less denoising.",
        "trained_on": "Phhofm's Nomos-Uni dataset with JPEG degradation (quality down to 40) and mixed "
                      "downscaling (bicubic, bilinear, box, nearest, lanczos).",
        "license": "CC-BY-4.0",
    },
    "denoise_realplksr_otf": {
        "architecture": "RealPLKSR (large-kernel super-resolution network), 1x",
        "used_for": "Denoising / compression clean-up without changing the resolution.",
        "trained_on": "Not documented in this project; the name indicates on-the-fly (Real-ESRGAN style) degradations.",
        "license": None,
        "flops_factor": 1.0,
    },
    "real-general": {
        "architecture": "RRDBNet (ESRGAN-style, 23 blocks), inferred from the weights",
        "used_for": "General-purpose photo upscaling (per the file name); highest quality, slow.",
        "trained_on": "Not documented in this project.",
        "license": None,
    },
    "official-general": {
        "architecture": "RRDBNet (ESRGAN-style, 23 blocks), inferred from the weights",
        "used_for": "General-purpose photo upscaling (per the file name); highest quality, slow.",
        "trained_on": "Not documented in this project.",
        "license": None,
    },
    "real-smooth": {
        "architecture": "RRDBNet (ESRGAN-style, 23 blocks), inferred from the weights",
        "used_for": "Smoother, less aggressive upscaling (per the file name); highest quality, slow.",
        "trained_on": "Not documented in this project.",
        "license": None,
    },
    "real-fine-tuned-faces": {
        "architecture": "RRDBNet (ESRGAN-style, 23 blocks), inferred from the weights",
        "used_for": "Photos with faces / portraits (per the file name); highest quality, slow.",
        "trained_on": "Not documented in this project; the name indicates fine-tuning on face images.",
        "license": None,
    },
}

MODEL_INFO_PRECISION_SUFFIX = re.compile(r"_(fp16|fp32)$", re.IGNORECASE)

MODEL_INFO_REALTIME_NOTES = {
    "AMD VideoSR (AMF)": {
        "display": "AMD VideoSR (AMF) (GPU, fixed-function)",
        "architecture": "AMD Video Super Resolution 1.0 (driver-side AMF filter, no weight file)",
        "used_for": "Real-time upscaling of any video to Full HD; the only option that keeps 60 fps at 1080p.",
        "trained_on": "Proprietary; sharpens luma only (this app restores the colour plane from the source).",
        "complexity": "Very light: runs on the GPU's video pipeline at 58+ fps for 1080p output.",
    },
}

MODEL_INFO_SCALE_PREFIX = re.compile(r"^\d+x[-_]", re.IGNORECASE)

NCNN_INPUT_BLOB = "in0"

NCNN_OUTPUT_BLOB = "out0"

# Immerkær's difference-of-Laplacians kernel: flat image regions and linear gradients give zero
# response, white noise of std s gives a Gaussian response of std 6s (the kernel's L2 norm).
NOISE_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)

NOISE_SAMPLE_PIXELS = 250_000

# Upper bound for the equal-tile split of a frame (beyond it the square-tile fallback is used).
ONNX_UPSCALER_MAX_GRID_TILES = 64

# Tiles in flight between the producer, the GPU and the post-processing thread.
ONNX_UPSCALER_NUM_SLOTS = 3

ONNX_UPSCALER_POST_THREADS = 1

OPENCL_CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035

OPENCL_CL_DEVICE_NAME = 0x102B

OPENCL_CL_DEVICE_TYPE_GPU = 1 << 2

OPENCL_CL_PLATFORM_NAME = 0x0902

OPENCL_ENV = "OPENCV_OPENCL_DEVICE"

OUTPUT_NAME = "frame_out"

PREVIEW_EFFECTS_GRAY_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)

# The contrast mean is computed on the CPU from a strided sample of about this many pixels.
PREVIEW_EFFECTS_MEAN_SAMPLE_PIXELS = 64 * 1024

PREVIEW_EFFECTS_PARAMS = ("brightness", "color", "contrast", "sharpness", "invert", "mean")

PREVIEW_MAX_SIZE = (1800, 1400)

# Encoding a 1080p frame on the CPU takes ~30-40 ms as JPEG and ~150 ms as PNG, so a single encoder
# thread capped non-AMF previews at ~25 / ~6 fps whatever the model speed. Frames are encoded on
# several threads and published in order; PNG needs more of them to keep up.
REALTIME_VIDEO_ENCODER_THREADS = {"jpeg85": 4, "jpeg95": 4, "png": 6}

# Unsharp mask that ramps in between REALTIME_VIDEO_SHARPEN_THRESHOLD and twice that local contrast, so noise and
# faint compression block edges are not amplified. On JPEG-compressed photos resized 2x this kept
# fidelity (PSNR) of the plain 0.15 unsharp mask while making the 8x8 block grid ~5 % less visible.
REALTIME_VIDEO_SHARPEN_AMOUNT = 0.35

REALTIME_VIDEO_SHARPEN_THRESHOLD = 9.0

# Below one 8-bit level FFDNet moves a photo by < 0.5 levels RMS and at most 0.2 dB closer to the
# clean image (measured with added noise; from sigma 1.24 on it gains 3 dB): not worth a pass.
RESTORATION_MIN_SIGMA = 1.1

# FBCNN keeps 64-channel tensors at the input resolution. The generic DirectML limit (weights.py,
# calibrated on RRDBNet) would allow 4K in one tile, but a failure there leaves the process without
# a usable DirectML device, so FBCNN keeps a 2.8x margin: up to 1440p is one tile, 4K is 3 strips.
RESTORER_MAX_TILE_PIXELS = 2560 * 1440

# Side of the crops the auto-strength probe looks at.
RESTORER_PROBE_CROP = 256

# Three 2x downsamplings.
RESTORER_SIZE_MULTIPLE = 8

RESTORER_TILE = 960

RESTORER_TILE_PAD = 32

# Enhancement settings shown on the Restore tab (reset with its scope, not with Upscale's).
RESTORE_KEYS = (
    "restore_mode",
    "restore_strength",
    "denoise_mode",
    "denoise_strength",
    "face_restoration",
    "temporal_denoise",
    "sharpen_strength",
)

RESTORE_MODES = ("off", "auto", "manual")

SIGMA_INPUT = "sigma"

SIZING_HEIGHT_NAMES = {1080: "1080p Full HD", 2160: "2160p 4K", 4320: "4320p 8K"}

SLIDER_DEFAULTS = {
    "Brightness": 100,
    "Color": 100,
    "Contrast": 100,
    "Sharpness": 100,
    "Blur": 0,
}

SLIDER_RANGES = {
    "Brightness": (0, 500),
    "Color": (0, 500),
    "Contrast": (0, 500),
    "Sharpness": (-500, 500),
    "Blur": (0, 1000),
}

STRENGTH_INPUT = "strength"

TARGET_HEIGHTS = (1080, 2160)

TEMPORAL_DIFF_WINDOW = (5, 5)

# Wider frames get optical flow at half resolution: ~3x faster, and noise hurts it less.
TEMPORAL_FULL_RES_FLOW_MAX_WIDTH = 1280

# Compressed video measures low noise (the codec smooths grain into blotches that still flicker),
# so the falloff never uses less than this many 8-bit levels.
TEMPORAL_MIN_SIGMA = 1.5

TEMPORAL_MODES = ("off", "light", "strong")

# Neighbour frames on each side, and how far (in multiples of the noise level) a neighbour pixel
# may differ from the centre frame before its weight falls off.
TEMPORAL_MODE_PARAMS = {"light": (1, 2.5), "strong": (2, 4.0)}

# Re-measured every this many frames (the estimate is smoothed anyway and costs a full-frame filter).
TEMPORAL_SIGMA_INTERVAL = 10

TEMPORAL_SIGMA_SMOOTHING = 0.8

TIME_ESTIMATE_COMPACT_FIT = {"fp16": (3.5, 106.0), "fp32": (2.6, 165.0)}

# SRVGGNetCompact runs every convolution at the input resolution: a * scale^2 + b * Mparams,
# fitted on the 2x/4x compact models (0.6-1.2M parameters, within 10 %).
TIME_ESTIMATE_COMPACT_MAX_PARAMS = 3_000_000

TIME_ESTIMATE_DECODE_MS_PER_MPX = 2.2

TIME_ESTIMATE_ENCODER_START_SECONDS = 0.3

# FFmpeg throughput including the raw-frame pipe, per output Mpx: hardware H.264 (AMF 4.9 ms at
# 720p, 29.1 ms at 4K) and libx264 -preset slow (12.8 ms at 720p, 115 ms at 4K, 263 ms at 5K).
TIME_ESTIMATE_HARDWARE_ENCODE_MS = (1.5, 3.4)

TIME_ESTIMATE_HARDWARE_TAIL_SECONDS = 0.1

# realesr-general-v3 4x through ncnn/Vulkan, relative to DirectML fp16.
TIME_ESTIMATE_NCNN_SLOWDOWN = 5.2

# Share of the OpenCL temporal-denoise time that delays a model running on the same GPU.
TIME_ESTIMATE_OPENCL_MODEL_SLOWDOWN = 0.05

# ONNX Runtime's CPU provider (used when DirectML is unavailable), relative to DirectML fp32.
TIME_ESTIMATE_ORT_CPU_SLOWDOWN = 60.0

# The reader shares the CPU with the model and encoder threads (measured 7-17 % slower).
TIME_ESTIMATE_READER_CONTENTION = 1.15

# INTER_AREA downscale of the model output in the writer (0.2 ms/Mpx for 2:1, 1.4 for 4:3).
TIME_ESTIMATE_RESIZE_MS_PER_MPX = 1.0

# No model selected: resize + edge sharpening, per output Mpx.
TIME_ESTIMATE_RESIZE_ONLY_MS_PER_OUTPUT_MPX = 24.0

# FBCNN artifact removal at the source resolution.
TIME_ESTIMATE_RESTORE_MS_PER_MPX = {"fp16": 215.0, "fp32": 375.0}

TIME_ESTIMATE_RRDB_MS_PER_MPX = {
    ("fp16", 2): 377.0, ("fp32", 2): 645.0,
    ("fp16", 4): 1650.0, ("fp32", 4): 2900.0,
    ("fp16", 8): 2300.0, ("fp32", 8): 4600.0,
}

# RRDBNet with 23 blocks (16.7M parameters). Lighter variants shrink only the trunk, which is
# 91 % of the cost (anime_6B, 4.5M parameters, runs at a third of it).
TIME_ESTIMATE_RRDB_PARAMS = 16_700_000

TIME_ESTIMATE_RRDB_TRUNK_SHARE = 0.91

# Restore-tab unsharp mask in the export writer, per output Mpx (the sharpening part of
# TIME_ESTIMATE_RESIZE_ONLY_MS_PER_OUTPUT_MPX).
TIME_ESTIMATE_SHARPEN_MS_PER_OUTPUT_MPX = 22.0

# Temporal denoise per frame: (fixed ms, ms per Mpx) on the CPU and through OpenCL.
TIME_ESTIMATE_TEMPORAL_COST = {
    ("light", False): (7.4, 68.4),
    ("strong", False): (10.7, 114.6),
    ("light", True): (22.0, 13.0),
    ("strong", True): (35.0, 21.2),
}

TIME_ESTIMATE_X264_MS_PER_MPX = 15.0

# libx264's lookahead still holds about this many frames when the input ends.
TIME_ESTIMATE_X264_TAIL_FRAMES = 20

# Final encode of upscaled/cut video. Upscaled detail is fine texture that a fast preset or a
# higher CRF smears into blocking, undoing what the model added.
VIDEO_EXPORT_X264_ARGS = ["-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p"]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

# Frames buffered between the decode, GPU and encode stages of the video upscale pipeline.
VIDEO_PIPELINE_DEPTH = 2

# Unsharp-mask amount at the Restore-tab sharpening strength 100 (the slider scales linearly,
# 0 = off; 50 gives 0.55).
VIDEO_SHARPEN_MAX_AMOUNT = 1.1

WEIGHTS_BACKEND_SUFFIX = " ({})"

# Compact (SRVGGNetCompact, ~1-2 MB) checkpoints; the RRDBNet models are much heavier.
WEIGHTS_COMPACT_MODEL_MARKERS = ("realesr-general", "animevideo", "compact")

# RRDBNet models run 64-channel convolutions at the *output* resolution, so one inference needs an
# output-sized tensor of that width. DirectML fails with 887A0001 above a size that depends on the
# model and then leaves the process without a usable DML device. Largest working / smallest failing
# output on an RX 6700 XT: fp16 4x 3072^2 / 3088^2 (the lowest; 8x works at 3328^2, 2x at 3200^2),
# fp32 2x and 4x 2176^2 / 2256^2. The limit is kept ~10 % below the largest working 4x output.
WEIGHTS_MAX_RRDB_OUTPUT_PIXELS_FP16 = 2880 * 2880
