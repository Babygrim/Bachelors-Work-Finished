import { setMuteButton } from './realtime_audio.js';

const $$ = (selector) => document.querySelector(selector);
let trimDragActive = false;

function formatClock(seconds) {
  const value = Math.max(0, Math.floor(seconds || 0));
  return `${String(Math.floor(value / 60)).padStart(2, '0')}:${String(value % 60).padStart(2, '0')}`;
}

function positionTrimHandles(start, end, duration) {
  const startPct = duration ? Math.max(0, Math.min(100, (start / duration) * 100)) : 0;
  const endPct = duration ? Math.max(0, Math.min(100, (end / duration) * 100)) : 100;
  $$('#trim-handle-start').style.left = `${startPct}%`;
  $$('#trim-handle-end').style.left = `${endPct}%`;
  $$('#trim-track-range').style.left = `${startPct}%`;
  $$('#trim-track-range').style.width = `${Math.max(0, endPct - startPct)}%`;
}

// Called from app.js on every state refresh; keeps the trim handles, label and the
// upscale/restore-panel notes in sync with the backend's trim range for the current video.
export function syncTrimTimeline(next) {
  const video = next?.video;
  if (!video || !$$('#trim-track')) return;
  const player = $$('#video-player');
  const duration = Number.isFinite(player?.duration) ? player.duration : (video.duration || 0);
  const hasTrim = video.trim_start != null && video.trim_end != null;
  const start = hasTrim ? video.trim_start : 0;
  const end = hasTrim ? video.trim_end : duration;
  if (!trimDragActive) positionTrimHandles(start, end, duration);
  $$('#trim-label').textContent = hasTrim
    ? `Test clip ${formatClock(start)}\u2013${formatClock(end)} (${formatClock(end - start)})`
    : 'Full video selected';
  const scope = hasTrim
    ? `only process the ${formatClock(end - start)} test clip above`
    : `process the full ${formatClock(duration)} video`;
  $$('#video-trim-note').textContent = `"Upscale video" will ${scope}.`;
  $$('#video-restore-trim-note').textContent = `"Restore video" will ${scope}.`;
  const running = Boolean(next.job?.running);
  $$('#trim-handle-start').disabled = running;
  $$('#trim-handle-end').disabled = running;
  $$('#trim-mark-start').disabled = running;
  $$('#trim-mark-end').disabled = running;
  $$('#trim-clear').disabled = running || !hasTrim;
  $$('#trim-cut').disabled = running || !hasTrim;
}

export function bindVideoControls({
  $, callApi, runAction, getState, videoPlayer, realtimePlayer, syncVideoTimeline,
  applyPreview, setScale, setToast, getVideoNativeSize, setVideoNativeSize,
  setPan, setSetting, pauseCurrentVideoForHistoryChange,
}) {
  let lastPositionSync = 0;
  let pendingRealtimePosition = null;
  let pendingRealtimeDirection = 0;

  function syncVideoPosition(force = false) {
    const state = getState();
    if (!state?.video || !Number.isFinite(videoPlayer.currentTime)) return;
    if (state.video.realtime_running) {
      syncVideoTimeline();
      return;
    }
    syncVideoTimeline();
    const now = performance.now();
    if (force || now - lastPositionSync >= 250) {
      lastPositionSync = now;
      callApi('set_video_position', videoPlayer.currentTime).catch(() => {});
    }
  }

  function getCurrentVideoPosition() {
    const state = getState();
    if (state?.video?.realtime_running) {
      const realtimePosition = Number(state.video.realtime_position);
      if (pendingRealtimePosition !== null) {
        const reached = pendingRealtimeDirection < 0
          ? realtimePosition <= pendingRealtimePosition
          : realtimePosition >= pendingRealtimePosition;
        if (reached) {
          pendingRealtimePosition = null;
          pendingRealtimeDirection = 0;
        }
      }
      if (pendingRealtimePosition !== null) {
        return pendingRealtimePosition;
      }
      if (
        state.video.realtime_transport === 'mse'
        && realtimePlayer.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA
      ) {
        return realtimePlayer.currentTime;
      }
      return Number.isFinite(state.video.realtime_position)
        ? state.video.realtime_position
        : 0;
    }
    pendingRealtimePosition = null;
    pendingRealtimeDirection = 0;
    return Number.isFinite(videoPlayer.currentTime) ? videoPlayer.currentTime : 0;
  }

  function seekVideo(seconds) {
    const state = getState();
    if (!state?.video) return;
    const realtime = state.video.realtime_running;
    const duration = realtime
      ? state.video.duration
      : videoPlayer.duration;
    if (!Number.isFinite(duration)) return;
    const position = Math.max(0, Math.min(duration, seconds));
    if (!realtime) {
      videoPlayer.currentTime = position;
      syncVideoPosition(true);
    } else {
      const current = getCurrentVideoPosition();
      pendingRealtimePosition = position;
      pendingRealtimeDirection = Math.sign(position - current) || 1;
      callApi('seek_video_realtime', position).catch((error) => {
        pendingRealtimePosition = null;
        pendingRealtimeDirection = 0;
        setToast(`Could not seek real-time preview: ${error.message}`, 'error');
      });
    }
  }

  async function pauseForStep() {
    videoPlayer.pause();
    const state = getState();
    if (!state?.video?.realtime_running || state.video.realtime_paused) return;
    if (state.video.realtime_transport === 'mse') realtimePlayer.pause();
    await runAction('set_video_realtime_paused', true);
  }

  videoPlayer.addEventListener('loadedmetadata', () => {
    const state = getState();
    if (state?.video && Number.isFinite(state.video.position)) {
      videoPlayer.currentTime = Math.min(state.video.position, videoPlayer.duration || state.video.position);
    }
    syncVideoTimeline();
  });
  videoPlayer.addEventListener('timeupdate', () => syncVideoPosition());
  videoPlayer.addEventListener('pause', () => syncVideoPosition(true));
  videoPlayer.addEventListener('ended', () => syncVideoPosition(true));
  videoPlayer.addEventListener('volumechange', syncVideoTimeline);
  realtimePlayer.addEventListener('timeupdate', syncVideoTimeline);

  $('#video-play').addEventListener('click', async () => {
    const state = getState();
    if (!state?.video) return;
    try {
      if (state.video.realtime_running) {
        const paused = !state.video.realtime_paused;
        if (paused && state.video.realtime_transport === 'mse') realtimePlayer.pause();
        const changed = await runAction('set_video_realtime_paused', paused);
        if (changed && !paused && state.video.realtime_transport === 'mse') {
          realtimePlayer.play().catch((error) => {
            setToast(`Could not resume video: ${error.message}`, 'error');
          });
        }
      } else if (videoPlayer.paused) {
        await videoPlayer.play();
      } else {
        videoPlayer.pause();
      }
    } catch (error) {
      setToast(`Could not control video: ${error.message}`, 'error');
    }
    syncVideoTimeline();
  });
  $('#video-realtime').addEventListener('click', async () => {
    const state = getState();
    if (!state?.video) return;
    const method = state.video.realtime_running
      ? 'stop_video_realtime'
      : 'start_video_realtime';
    if (method === 'start_video_realtime') {
      const position = getCurrentVideoPosition();
      const wasPaused = videoPlayer.paused;
      videoPlayer.pause();
      const started = await runAction(
        method,
        position,
        $('#video-realtime-mode').value,
        Number($('#video-realtime-resolution').value),
      );
      if (!started) {
        videoPlayer.currentTime = position;
        if (!wasPaused) {
          try {
            await videoPlayer.play();
          } catch (error) {
            setToast(`Could not resume video: ${error.message}`, 'error');
          }
        }
      } else if (wasPaused) {
        await runAction('set_video_realtime_paused', true);
      }
    } else {
      const position = state.video.realtime_position || 0;
      const wasPaused = state.video.realtime_paused;
      const stoppedPosition = await runAction(method);
      videoPlayer.currentTime = Number.isFinite(stoppedPosition)
        ? stoppedPosition
        : position;
      if (wasPaused) {
        videoPlayer.pause();
      } else {
        try {
          await videoPlayer.play();
        } catch (error) {
          setToast(`Could not resume video: ${error.message}`, 'error');
        }
      }
    }
  });
  videoPlayer.addEventListener('pause', async () => {
    const state = getState();
    if (
      state?.video?.realtime_running
      && !state.video.realtime_paused
      && !videoPlayer.hidden
    ) {
      await runAction('set_video_realtime_paused', true);
    }
  });
  $('#video-realtime-resolution').addEventListener('change', async (event) => {
    const state = getState();
    const factor = Number(event.target.value);
    const option = state?.video?.realtime_options?.find(
      (item) => item.factor === factor,
    );
    if (!option?.models.length) return;
    const model = option.models.includes($('#video-realtime-mode').value)
      ? $('#video-realtime-mode').value
      : option.models[0];
    $('#video-realtime-mode').value = model;
    await runAction('set_video_realtime_options', factor, model);
  });
  $('#video-realtime-mode').addEventListener('change', async (event) => {
    const factor = Number($('#video-realtime-resolution').value);
    await runAction('set_video_realtime_options', factor, event.target.value);
  });
  $('#video-realtime-format').addEventListener('change', async (event) => {
    await runAction(
      'set_video_realtime_options',
      Number($('#video-realtime-resolution').value),
      $('#video-realtime-mode').value,
      event.target.value,
    );
  });
  $('#video-output-resolution').addEventListener('change', (event) => {
    setSetting('factor', Number(event.target.value));
  });
  $('#video-model-select').addEventListener('change', (event) => {
    setSetting('model', event.target.value);
  });
  $('#video-size').addEventListener('click', () => {
    setVideoNativeSize(!getVideoNativeSize());
    setPan({ x: 0, y: 0 });
    const state = getState();
    if (state) applyPreview(state);
    $('#video-size').textContent = getVideoNativeSize() ? 'Fit' : '1:1';
    $('#video-size').title = getVideoNativeSize() ? 'Fit video to canvas' : 'View at original pixel size';
  });
  $('#video-zoom').addEventListener('input', (event) => setScale(event.target.value));
  $('#video-rewind').addEventListener('click', () => seekVideo(getCurrentVideoPosition() - 10));
  $('#video-forward').addEventListener('click', () => seekVideo(getCurrentVideoPosition() + 10));
  $('#video-step-back').addEventListener('click', async () => {
    await pauseForStep();
    seekVideo(getCurrentVideoPosition() - 1 / (getState()?.video?.fps || 30));
  });
  $('#video-step-forward').addEventListener('click', async () => {
    await pauseForStep();
    seekVideo(getCurrentVideoPosition() + 1 / (getState()?.video?.fps || 30));
  });
  $('#video-mute').addEventListener('click', () => {
    videoPlayer.muted = !videoPlayer.muted;
    setMuteButton($('#video-mute'), videoPlayer.muted);
    syncVideoTimeline();
  });
  $('#video-volume').addEventListener('input', (event) => {
    const volume = Number(event.target.value);
    videoPlayer.volume = volume;
    videoPlayer.muted = volume === 0;
    syncVideoTimeline();
  });
  const stage = $('#stage');
  const fullscreenButton = $('#video-fullscreen');
  const fullscreenToolbars = [$('#video-toolbar'), $('#video-tools-bottom')].map((element) => ({
    element,
    parent: element.parentNode,
    next: element.nextSibling,
  }));
  let fullscreenControlsTimer = null;
  let fullscreenWindowSync = Promise.resolve();

  function showFullscreenControls() {
    if (document.fullscreenElement !== stage) return;
    clearTimeout(fullscreenControlsTimer);
    stage.classList.remove('fullscreen-idle');
    fullscreenControlsTimer = setTimeout(() => {
      stage.classList.add('fullscreen-idle');
    }, 5000);
  }

  stage.addEventListener('pointermove', showFullscreenControls);
  stage.addEventListener('pointerdown', showFullscreenControls);
  stage.addEventListener('focusin', showFullscreenControls);
  stage.addEventListener('keydown', showFullscreenControls);
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape' || document.fullscreenElement !== stage) return;
    event.preventDefault();
    document.exitFullscreen().catch((error) => {
      setToast(`Could not exit full screen: ${error.message}`, 'error');
    });
  });
  fullscreenButton.addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await stage.requestFullscreen();
      }
    } catch (error) {
      setToast(`Could not change full screen: ${error.message}`, 'error');
    }
  });
  document.addEventListener('fullscreenchange', () => {
    const fullscreen = document.fullscreenElement === stage;
    clearTimeout(fullscreenControlsTimer);
    stage.classList.remove('fullscreen-idle');
    for (const { element, parent, next } of fullscreenToolbars) {
      if (fullscreen) stage.appendChild(element);
      else parent.insertBefore(element, next);
    }
    fullscreenButton.title = fullscreen ? 'Exit full screen (Esc)' : 'Full-screen video';
    fullscreenButton.setAttribute('aria-label', fullscreenButton.title);
    fullscreenButton.setAttribute('aria-pressed', String(fullscreen));
    if (window.pywebview?.api) {
      fullscreenWindowSync = fullscreenWindowSync
        .then(() => callApi('set_video_fullscreen', fullscreen))
        .catch((error) => {
          setToast(`Could not change window full screen: ${error.message}`, 'error');
        });
    }
    if (fullscreen) showFullscreenControls();
    const state = getState();
    if (state) applyPreview(state);
  });
  $('#video-seek').addEventListener('input', (event) => {
    const state = getState();
    const duration = state?.video?.realtime_running
      ? state.video.duration
      : videoPlayer.duration;
    if (Number.isFinite(duration)) {
      seekVideo((Number(event.target.value) / 1000) * duration);
    }
  });
  $('#save-video-frame-side').addEventListener('click', async () => {
    await pauseCurrentVideoForHistoryChange();
    await runAction('save_video_frame', getCurrentVideoPosition());
  });
  $('#crop-video-frame').addEventListener('click', () => {
    $('#stage').classList.add('cropping');
    $('#crop-button').classList.add('active');
    setToast('Drag over the current frame to create a cropped image.');
  });

  function trimDuration() {
    const state = getState();
    return Number.isFinite(videoPlayer.duration) ? videoPlayer.duration : (state?.video?.duration || 0);
  }

  function currentTrim() {
    const state = getState();
    const duration = trimDuration();
    const hasTrim = state?.video?.trim_start != null && state?.video?.trim_end != null;
    return {
      start: hasTrim ? state.video.trim_start : 0,
      end: hasTrim ? state.video.trim_end : duration,
      duration,
    };
  }

  function bindTrimHandle(isStart) {
    const handle = $(isStart ? '#trim-handle-start' : '#trim-handle-end');
    handle.addEventListener('pointerdown', (event) => {
      if (handle.disabled) return;
      event.preventDefault();
      trimDragActive = true;
      handle.setPointerCapture(event.pointerId);
      const track = $('#trim-track');
      const minGap = 1 / (getState()?.video?.fps || 30);
      let pending = null;
      const move = (moveEvent) => {
        const { start, end, duration } = currentTrim();
        if (!duration) return;
        const rect = track.getBoundingClientRect();
        const fraction = rect.width ? Math.max(0, Math.min(1, (moveEvent.clientX - rect.left) / rect.width)) : 0;
        const time = fraction * duration;
        pending = isStart
          ? [Math.min(time, end - minGap), end]
          : [start, Math.max(time, start + minGap)];
        positionTrimHandles(pending[0], pending[1], duration);
      };
      const finish = async () => {
        track.removeEventListener('pointermove', move);
        handle.removeEventListener('pointerup', finish);
        handle.removeEventListener('pointercancel', finish);
        trimDragActive = false;
        if (pending) await runAction('set_video_trim', pending[0], pending[1]);
      };
      track.addEventListener('pointermove', move);
      handle.addEventListener('pointerup', finish, { once: true });
      handle.addEventListener('pointercancel', finish, { once: true });
    });
  }
  bindTrimHandle(true);
  bindTrimHandle(false);

  $('#trim-mark-start').addEventListener('click', async () => {
    const { end, duration } = currentTrim();
    if (!duration) return;
    const minGap = 1 / (getState()?.video?.fps || 30);
    const start = Math.max(0, Math.min(getCurrentVideoPosition(), end - minGap));
    await runAction('set_video_trim', start, end);
  });
  $('#trim-mark-end').addEventListener('click', async () => {
    const { start, duration } = currentTrim();
    if (!duration) return;
    const minGap = 1 / (getState()?.video?.fps || 30);
    const end = Math.min(duration, Math.max(getCurrentVideoPosition(), start + minGap));
    await runAction('set_video_trim', start, end);
  });
  $('#trim-clear').addEventListener('click', () => runAction('clear_video_trim'));
  $('#trim-cut').addEventListener('click', () => runAction('cut_video_clip'));
}
