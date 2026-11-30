import { renderModelInfo, syncModelSelect } from './model_info.js';

const RESTORE_HINT = 'Cleans compression blocking and ringing before upscaling so the model does not sharpen it.';
const RESTORE_MISSING = 'Not installed: put fbcnn_color.pth in weights/restore and run scripts/export_onnx.py.';

function pendingOr(pendingSettings, key, fallback) {
  return pendingSettings.has(key) ? pendingSettings.get(key) : fallback;
}

// `prefix` selects the image ('') or video ('video-') copy of the artifact-removal controls.
export function syncRestoreControls(prefix, next, pendingSettings, disabled) {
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

export function bindRestoreControls(prefix, setSetting) {
  document.querySelector(`#${prefix}restore-mode`).addEventListener('change', (event) => {
    document.querySelector(`#${prefix}restore-strength-group`).hidden = event.target.value !== 'manual';
    setSetting('restore_mode', event.target.value);
  });
  document.querySelector(`#${prefix}restore-strength`).addEventListener('input', (event) => {
    document.querySelector(`#${prefix}restore-strength-value`).textContent = event.target.value;
    setSetting('restore_strength', Number(event.target.value));
  });
}

export function syncEnhanceControls(next, pendingSettings) {
  const enhancement = next.settings.enhancement;
  const factor = pendingSettings.has('factor')
    ? pendingSettings.get('factor')
    : enhancement.factor;
  document.querySelectorAll('[data-factor]').forEach((button) => {
    button.classList.toggle('selected', Number(button.dataset.factor) === factor);
  });
  document.querySelector('#keep-size').checked = pendingSettings.has('keep_size')
    ? pendingSettings.get('keep_size')
    : enhancement.keep_size;
  document.querySelector('#face-restoration').checked = pendingSettings.has('face_restoration')
    ? pendingSettings.get('face_restoration')
    : enhancement.face_restoration;
  syncRestoreControls('', next, pendingSettings, next.job.running);

  const model = document.querySelector('#model-select');
  syncModelSelect(model, next.models, next.model_info);
  model.value = pendingSettings.has('model')
    ? pendingSettings.get('model')
    : enhancement.model;
  model.disabled = !next.models.length;
  renderModelInfo(document.querySelector('#model-info'), next.model_info?.[model.value]);
  document.querySelector('#upscale-button').disabled = !next.models.length || next.job.running;
}

export function bindEnhanceControls(setSetting, runAction) {
  document.querySelectorAll('[data-factor]').forEach((button) => {
    button.addEventListener('click', () => setSetting('factor', Number(button.dataset.factor)));
  });
  document.querySelector('#model-select').addEventListener('change', (event) => {
    setSetting('model', event.target.value);
  });
  document.querySelector('#keep-size').addEventListener('change', (event) => {
    setSetting('keep_size', event.target.checked);
  });
  document.querySelector('#face-restoration').addEventListener('change', (event) => {
    setSetting('face_restoration', event.target.checked);
  });
  bindRestoreControls('', setSetting);
  document.querySelector('#upscale-button').addEventListener('click', () => {
    if (!document.querySelector('#model-select').value) return;
    runAction('start_operation', 'upscale');
  });
}
