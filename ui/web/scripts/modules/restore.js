// Restore tab: compression-artifact removal (FBCNN), denoising and face restoration for photos;
// temporal denoise and FBCNN for videos. "Restore image"/"Restore video" run them on their own,
// and upscaling runs them first while "Apply restoration" (Upscale tab) is on.
const RESTORE_HINT = 'Cleans compression blocking and ringing before upscaling so the model does not sharpen it.';
const RESTORE_MISSING = 'Not installed: put fbcnn_color.pth in weights/restore and run scripts/export_onnx.py.';
const DENOISE_HINT = 'FFDNet. Auto measures the noise level and leaves clean images untouched.';
const DENOISE_FALLBACK = 'FFDNet not installed (put ffdnet_color.pth in weights/restore and run '
  + 'scripts/export_onnx.py): a bilateral filter is used instead.';

function pendingOr(pendingSettings, key, fallback) {
  return pendingSettings.has(key) ? pendingSettings.get(key) : fallback;
}

// `prefix` selects the image ('') or video ('video-') copy of the artifact-removal controls.
function syncRestoreControls(prefix, next, pendingSettings, disabled) {
  const enhancement = next.settings.enhancement;
  const available = next.restoration_available;
  const mode = document.querySelector(`#${prefix}restore-mode`);
  const strength = document.querySelector(`#${prefix}restore-strength`);
  mode.value = available ? pendingOr(pendingSettings, 'restore_mode', enhancement.restore_mode) : 'off';
  mode.disabled = !available || disabled;
  if (document.activeElement !== strength) {
    strength.value = pendingOr(pendingSettings, 'restore_strength', enhancement.restore_strength);
  }
  strength.disabled = mode.disabled;
  document.querySelector(`#${prefix}restore-strength-value`).textContent = strength.value;
  document.querySelector(`#${prefix}restore-strength-group`).hidden = mode.value !== 'manual';
  document.querySelector(`#${prefix}restore-note`).textContent = available ? RESTORE_HINT : RESTORE_MISSING;
}

function bindRestoreControls(prefix, setSetting) {
  document.querySelector(`#${prefix}restore-mode`).addEventListener('change', (event) => {
    document.querySelector(`#${prefix}restore-strength-group`).hidden = event.target.value !== 'manual';
    setSetting('restore_mode', event.target.value);
  });
  document.querySelector(`#${prefix}restore-strength`).addEventListener('input', (event) => {
    document.querySelector(`#${prefix}restore-strength-value`).textContent = event.target.value;
    setSetting('restore_strength', Number(event.target.value));
  });
}

function artifactRemovalOn(next, pendingSettings) {
  return next.restoration_available
    && pendingOr(pendingSettings, 'restore_mode', next.settings.enhancement.restore_mode) !== 'off';
}

// Photo steps that "Restore image" (and upscaling) would run with the settings shown.
function imageRestoreSteps(next, pendingSettings) {
  const enhancement = next.settings.enhancement;
  const steps = [];
  if (artifactRemovalOn(next, pendingSettings)) steps.push('artifact removal');
  if (pendingOr(pendingSettings, 'denoise_mode', enhancement.denoise_mode) !== 'off') {
    steps.push('denoising');
  }
  if (pendingOr(pendingSettings, 'face_restoration', enhancement.face_restoration)) {
    steps.push('face restoration');
  }
  return steps;
}

function videoSharpenStrength(next, pendingSettings) {
  return Number(pendingOr(pendingSettings, 'sharpen_strength', next.settings.enhancement.sharpen_strength ?? 0));
}

// Video steps in the export's order: temporal denoise runs on decoded frames, then FBCNN, and the
// unsharp mask on the final output frames.
function videoRestoreSteps(next, pendingSettings) {
  const steps = [];
  if (pendingOr(pendingSettings, 'temporal_denoise', next.settings.enhancement.temporal_denoise) !== 'off') {
    steps.push('temporal denoise');
  }
  if (artifactRemovalOn(next, pendingSettings)) steps.push('artifact removal');
  if (videoSharpenStrength(next, pendingSettings) > 0) steps.push('sharpening');
  return steps;
}

// `prefix` selects the photo ('') or video ('video-') "Apply restoration" switch and its summary.
function syncApplyRestoration(prefix, next, pendingSettings, steps, locked) {
  const toggle = document.querySelector(`#${prefix}apply-restoration`);
  // Missing means on, as in the backend.
  toggle.checked = pendingOr(
    pendingSettings, 'apply_restoration', next.settings.enhancement.apply_restoration !== false,
  );
  toggle.disabled = locked;
  let summary = 'No Restore tab steps are on.';
  if (steps.length) {
    summary = toggle.checked
      ? `Restore tab steps included: ${steps.join(', ')}.`
      : `Restore tab steps skipped: ${steps.join(', ')}.`;
  }
  document.querySelector(`#${prefix}upscale-restore-summary`).textContent = summary;
}

export function syncImageRestoreControls(next, pendingSettings, locked) {
  const enhancement = next.settings.enhancement;
  syncRestoreControls('', next, pendingSettings, locked);
  const mode = document.querySelector('#denoise-mode');
  const strength = document.querySelector('#denoise-strength');
  mode.value = pendingOr(pendingSettings, 'denoise_mode', enhancement.denoise_mode);
  mode.disabled = locked;
  if (document.activeElement !== strength) {
    strength.value = pendingOr(pendingSettings, 'denoise_strength', enhancement.denoise_strength);
  }
  strength.disabled = locked;
  document.querySelector('#denoise-strength-value').textContent = strength.value;
  document.querySelector('#denoise-strength-group').hidden = mode.value !== 'manual';
  document.querySelector('#denoise-note').textContent = next.denoise_neural ? DENOISE_HINT : DENOISE_FALLBACK;
  const faces = document.querySelector('#face-restoration');
  faces.checked = pendingOr(pendingSettings, 'face_restoration', enhancement.face_restoration);
  faces.disabled = locked;
  const steps = imageRestoreSteps(next, pendingSettings);
  document.querySelector('#restore-button').disabled = locked || !steps.length;
  syncApplyRestoration('', next, pendingSettings, steps, locked);
}

// `locked` covers jobs and the real-time preview; sharpening stays adjustable during the preview.
export function syncVideoRestoreControls(next, pendingSettings, locked, jobRunning) {
  syncRestoreControls('video-', next, pendingSettings, locked);
  const temporal = document.querySelector('#video-temporal-denoise');
  temporal.value = pendingOr(pendingSettings, 'temporal_denoise', next.settings.enhancement.temporal_denoise);
  temporal.disabled = locked;
  const sharpen = document.querySelector('#video-sharpen-strength');
  if (document.activeElement !== sharpen) sharpen.value = videoSharpenStrength(next, pendingSettings);
  sharpen.disabled = jobRunning;
  document.querySelector('#video-sharpen-strength-value').textContent = sharpen.value;
  const steps = videoRestoreSteps(next, pendingSettings);
  document.querySelector('#video-restore-button').disabled = locked || !steps.length;
  syncApplyRestoration('video-', next, pendingSettings, steps, locked);
}

// Real-time tab switch. It is read when the preview starts, so it is locked while the preview runs;
// AMD VideoSR feeds frames straight to the GPU scaler, so there only sharpening applies.
export function syncRealtimeRestoration(next, pendingSettings, locked, amdVideoSr) {
  const toggle = document.querySelector('#video-realtime-apply-restoration');
  toggle.checked = pendingOr(
    pendingSettings, 'realtime_apply_restoration', next.settings.enhancement.realtime_apply_restoration !== false,
  );
  toggle.disabled = locked;
  const steps = videoRestoreSteps(next, pendingSettings);
  const applied = amdVideoSr ? steps.filter((step) => step === 'sharpening') : steps;
  let summary = 'No Restore tab steps are on.';
  if (steps.length && !toggle.checked) {
    summary = `Restore tab steps skipped: ${steps.join(', ')}.`;
  } else if (applied.length) {
    summary = `Restore tab steps included: ${applied.join(', ')}.`;
    if (applied.length < steps.length) summary += ' AMD VideoSR runs only sharpening.';
    if (applied.some((step) => step !== 'sharpening')) {
      summary += ' Denoising and artifact removal slow the preview down considerably.';
    }
  } else if (steps.length) {
    summary = 'AMD VideoSR runs only sharpening; the other Restore tab steps are skipped.';
  }
  document.querySelector('#video-realtime-restore-summary').textContent = summary;
}

export function bindRestoreTab(setSetting, runAction) {
  bindRestoreControls('', setSetting);
  bindRestoreControls('video-', setSetting);
  document.querySelector('#denoise-mode').addEventListener('change', (event) => {
    document.querySelector('#denoise-strength-group').hidden = event.target.value !== 'manual';
    setSetting('denoise_mode', event.target.value);
  });
  document.querySelector('#denoise-strength').addEventListener('input', (event) => {
    document.querySelector('#denoise-strength-value').textContent = event.target.value;
    setSetting('denoise_strength', Number(event.target.value));
  });
  document.querySelector('#face-restoration').addEventListener('change', (event) => {
    setSetting('face_restoration', event.target.checked);
  });
  document.querySelector('#video-temporal-denoise').addEventListener('change', (event) => {
    setSetting('temporal_denoise', event.target.value);
  });
  document.querySelector('#video-sharpen-strength').addEventListener('input', (event) => {
    document.querySelector('#video-sharpen-strength-value').textContent = event.target.value;
    setSetting('sharpen_strength', Number(event.target.value));
  });
  for (const prefix of ['', 'video-']) {
    document.querySelector(`#${prefix}apply-restoration`).addEventListener('change', (event) => {
      setSetting('apply_restoration', event.target.checked);
    });
  }
  document.querySelector('#video-realtime-apply-restoration').addEventListener('change', (event) => {
    setSetting('realtime_apply_restoration', event.target.checked);
  });
  document.querySelector('#restore-button').addEventListener('click', () => {
    runAction('start_operation', 'restore');
  });
}
