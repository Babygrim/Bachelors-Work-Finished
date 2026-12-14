"""Select the OpenCL device OpenCV uses for UMat work (temporal denoise, bilateral, sharpening).

OpenCV picks the first GPU the OpenCL loader reports, which on a desktop with a discrete card and
an Intel CPU is often the integrated GPU. It only accepts a choice through OPENCV_OPENCL_DEVICE,
read once before first use, so the devices are listed directly through the OpenCL driver at startup.
"""

import ctypes
import os
import sys

import cv2

from core.config.constants import (
    OPENCL_CL_DEVICE_HOST_UNIFIED_MEMORY as _CL_DEVICE_HOST_UNIFIED_MEMORY,
    OPENCL_CL_DEVICE_NAME as _CL_DEVICE_NAME,
    OPENCL_CL_DEVICE_TYPE_GPU as _CL_DEVICE_TYPE_GPU,
    OPENCL_CL_PLATFORM_NAME as _CL_PLATFORM_NAME,
    OPENCL_ENV as _ENV,
)


def _load_opencl():
    try:
        return ctypes.WinDLL("OpenCL.dll") if sys.platform == "win32" else ctypes.CDLL("libOpenCL.so.1")
    except OSError:
        return None


def _info(function, handle, param):
    size = ctypes.c_size_t()
    if function(handle, param, 0, None, ctypes.byref(size)) != 0 or not size.value:
        return b""
    buffer = ctypes.create_string_buffer(size.value)
    if function(handle, param, size, buffer, None) != 0:
        return b""
    return buffer.raw


def _text(raw):
    return raw.rstrip(b"\0").decode("utf-8", errors="replace").strip()


def gpu_devices():
    """(platform name, device name, is_integrated) for every OpenCL GPU on the system."""
    lib = _load_opencl()
    if lib is None:
        return []
    lib.clGetPlatformIDs.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    lib.clGetPlatformInfo.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)
    ]
    lib.clGetDeviceIDs.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)
    ]
    lib.clGetDeviceInfo.argtypes = lib.clGetPlatformInfo.argtypes

    count = ctypes.c_uint()
    if lib.clGetPlatformIDs(0, None, ctypes.byref(count)) != 0 or not count.value:
        return []
    platforms = (ctypes.c_void_p * count.value)()
    lib.clGetPlatformIDs(count.value, platforms, None)
    devices = []
    for platform in platforms:
        platform_name = _text(_info(lib.clGetPlatformInfo, platform, _CL_PLATFORM_NAME))
        device_count = ctypes.c_uint()
        if lib.clGetDeviceIDs(platform, _CL_DEVICE_TYPE_GPU, 0, None, ctypes.byref(device_count)) != 0:
            continue
        handles = (ctypes.c_void_p * device_count.value)()
        lib.clGetDeviceIDs(platform, _CL_DEVICE_TYPE_GPU, device_count.value, handles, None)
        for device in handles:
            name = _text(_info(lib.clGetDeviceInfo, device, _CL_DEVICE_NAME))
            unified = _info(lib.clGetDeviceInfo, device, _CL_DEVICE_HOST_UNIFIED_MEMORY)
            devices.append((platform_name, name, bool(int.from_bytes(unified[:4] or b"\0", "little"))))
    return devices


def prefer_discrete_gpu():
    """Pin OpenCV to the first discrete GPU (call before any OpenCL use). Returns the chosen spec."""
    if os.environ.get(_ENV):
        return os.environ[_ENV]
    try:
        devices = gpu_devices()
    except Exception:
        return None
    for platform_name, device_name, integrated in devices:
        if not integrated and ":" not in platform_name + device_name:
            os.environ[_ENV] = f"{platform_name}:GPU:{device_name}"
            return os.environ[_ENV]
    return None


def opencl_available():
    """OpenCV has a usable OpenCL device.

    haveOpenCL() alone is not enough: when OPENCV_OPENCL_DEVICE matches nothing it stays True while
    the device is empty and every UMat operation silently runs on the CPU.
    """
    return cv2.ocl.haveOpenCL() and cv2.ocl.useOpenCL() and bool(cv2.ocl.Device.getDefault().name())


def opencl_summary():
    """Name and kind of the device OpenCV actually uses, for logging."""
    if not opencl_available():
        return {"opencl": False, "requested": os.environ.get(_ENV)}
    device = cv2.ocl.Device.getDefault()
    return {
        "opencl": True,
        "device": device.name(),
        "vendor": device.vendorName(),
        "discrete": not device.hostUnifiedMemory(),
        "requested": os.environ.get(_ENV),
    }


def opencl_is_discrete():
    """True when OpenCV's OpenCL device has its own memory (a discrete GPU)."""
    return opencl_available() and not cv2.ocl.Device.getDefault().hostUnifiedMemory()
