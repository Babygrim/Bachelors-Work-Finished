"""Settings management for media operations."""

from core.application_modules.shared import SLIDER_DEFAULTS, SLIDER_RANGES
from core.models.denoiser import DENOISE_MODES, MAX_SIGMA
from core.models.restorer import RESTORE_MODES, restoration_model
from core.processing.temporal_denoise import TEMPORAL_MODES
from core.processing.output_size import is_target
from core.services.app_logging import log_event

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
BOOLEAN_KEYS = ("keep_size", "apply_restoration", "face_restoration")


def _get_available_modules(entry):
    """Determine available modules for entry kind.
    
    Args:
        entry: Media entry dict
        
    Returns:
        Tuple of available module names
    """
    if entry and entry["kind"] == "video":
        return ("Video_Enhancement",)
    return ("Image_Effects", "Resolution_Enhancement")


def _validate_setting_value(key, value, entry):
    """Validate setting value before applying.
    
    Args:
        key: Setting key
        value: Setting value
        entry: Media entry dict
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if key in SLIDER_RANGES:
        try:
            int(value)
            return True, None
        except (ValueError, TypeError):
            return False, f"Invalid value for {key}"
    
    if key == "Inversion":
        return True, None
    
    if key == "factor":
        try:
            factor = int(value)
            if factor not in (2, 4, 8) and not (
                entry["kind"] == "video" and is_target(factor)
            ):
                return False, f"Invalid scale factor: {factor}"
            return True, None
        except (ValueError, TypeError):
            return False, "Factor must be an integer"
    
    if key == "model":
        return True, None
    
    if key in BOOLEAN_KEYS:
        return True, None

    if key == "restore_mode":
        if value not in RESTORE_MODES:
            return False, f"Invalid restore mode: {value}"
        if value != "off" and restoration_model() is None:
            return False, "Artifact removal model is not installed"
        return True, None

    if key == "temporal_denoise":
        if value not in TEMPORAL_MODES:
            return False, f"Invalid temporal denoise mode: {value}"
        return True, None

    if key == "denoise_mode":
        if value not in DENOISE_MODES:
            return False, f"Invalid denoise mode: {value}"
        return True, None

    if key in ("restore_strength", "denoise_strength", "sharpen_strength"):
        try:
            int(value)
            return True, None
        except (ValueError, TypeError):
            return False, f"Invalid value for {key}"

    return False, f"Unknown setting: {key}"


class SettingsManager:
    """Manages settings operations within OperationsModule context."""
    
    def __init__(self, operations_module):
        """Initialize with reference to parent OperationsModule."""
        self.module = operations_module
    
    def set_module(self, module):
        """Set the current processing module.
        
        Args:
            module: Module name to set
            
        Returns:
            True if successful, False otherwise
        """
        with self.module._lock:
            entry = self.module._current()
            available = _get_available_modules(entry)
            if module not in available:
                return False
            self.module._module = module
            self.module._touch()
        return True
    
    def set_setting(self, key, value):
        """Set a configuration setting with validation.
        
        Args:
            key: Setting key
            value: Setting value
            
        Returns:
            True if successful, False otherwise
        """
        with self.module._lock:
            entry = self.module._current()
            if not entry or entry["image_loading"] or self.module._job["running"]:
                return False
            
            is_valid, error_msg = _validate_setting_value(key, value, entry)
            if not is_valid:
                return False
            
            if key in SLIDER_RANGES:
                minimum, maximum = SLIDER_RANGES[key]
                entry["settings"]["effects"][key] = max(minimum, min(maximum, int(value)))
            elif key == "Inversion":
                entry["settings"]["effects"][key] = bool(value)
            elif key == "factor":
                factor = int(value)
                if factor not in (2, 4, 8) and not (
                    entry["kind"] == "video" and is_target(factor)
                ):
                    return False
                if entry["kind"] == "video" and not any(
                    option["factor"] == factor
                    for option in self.module._video_output_options(entry)
                ):
                    return False
                enhancement = entry["settings"]["enhancement"]
                enhancement["factor"] = factor
                models = (
                    self.module._video_models_for_factor(factor, entry)
                    if entry["kind"] == "video"
                    else self.module._models_for_factor(factor)
                )
                enhancement["model"] = models[0] if models else ""
            elif key == "model":
                choices = (
                    self.module._video_models_for_factor(entry["settings"]["enhancement"]["factor"], entry)
                    if entry["kind"] == "video"
                    else self.module._models_for_factor(entry["settings"]["enhancement"]["factor"])
                )
                if value not in choices:
                    return False
                entry["settings"]["enhancement"][key] = value
            elif key in BOOLEAN_KEYS:
                entry["settings"]["enhancement"][key] = bool(value)
            elif key in ("restore_mode", "temporal_denoise", "denoise_mode"):
                entry["settings"]["enhancement"][key] = value
            elif key in ("restore_strength", "sharpen_strength"):
                entry["settings"]["enhancement"][key] = max(0, min(100, int(value)))
            elif key == "denoise_strength":
                entry["settings"]["enhancement"][key] = max(0, min(MAX_SIGMA, int(value)))
            else:
                return False
            
            self.module._touch(preview=key in SLIDER_RANGES or key == "Inversion")
            log_event("setting_changed", key=key, value=value)
            processor = entry.get("realtime_processor") if key == "sharpen_strength" else None
        if processor is not None and processor.running:
            # The real-time preview picks up the new strength on its next frame.
            processor.set_sharpen_strength(entry["settings"]["enhancement"]["sharpen_strength"])
        return True
    
    def reset_module(self, scope=None):
        """Reset settings to defaults.

        Args:
            scope: 'adjust' (image effects), 'restore' (Restore tab), 'upscale' (upscale settings)
                or None for everything that applies to the current media.

        Returns:
            True if successful, False otherwise
        """
        with self.module._lock:
            entry = self.module._current()
            if not entry or entry["image_loading"] or self.module._job["running"]:
                return False
            is_image = entry["kind"] == "image"
            if is_image and scope in (None, "adjust"):
                entry["settings"]["effects"] = {**SLIDER_DEFAULTS, "Inversion": False}
            defaults = self.module._default_settings()["enhancement"]
            if not is_image:
                # The default 2x option may be merged into a 1080p option for this video.
                first_option = self.module._video_output_options(entry)[0]["factor"]
                models = self.module._video_models_for_factor(first_option, entry)
                defaults.update(factor=first_option, model=models[0] if models else "")
            enhancement = entry["settings"]["enhancement"]
            if scope in (None, "restore"):
                enhancement.update({key: defaults[key] for key in RESTORE_KEYS})
            if scope in (None, "upscale"):
                enhancement.update(
                    {key: value for key, value in defaults.items() if key not in RESTORE_KEYS}
                )
            self.module._touch(preview=is_image and scope in (None, "adjust"))
        return True
