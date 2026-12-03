# core/services/realtime_video.py — обробка та передавання кадрів під час перегляду
    success, frame = capture.read()
    if not success:
        break
    # Кадр з кешу передається одразу
    cached = self._get_cached_frame(frame_index)
    if cached is not None:
        if inflight:
            complete(inflight)
            inflight = None
        self._cache_hits += 1
        self._publish_jpeg(cached, frame_index, fps)
    else:
        # Новий кадр: масштабування, стиснення в JPEG, кеш
        self._cache_misses += 1
        output = self._process_frame(frame, upscaler, self.output_size)
        if encoder_pool is None:
            encoded = self._encode_jpeg(output)
            if encoded is None:
                frame_index += 1
                continue
            self._cache_frame(frame_index, encoded)
            self._publish_jpeg(encoded, frame_index, fps)
        else:
            previous = inflight
            inflight = (frame_index, encoder_pool.submit(self._encode_jpeg, output))
            if previous:
                complete(previous)
    frame_index += 1
    # Очікування моменту показу наступного кадру
    next_frame_time += frame_interval
    delay = next_frame_time - time.monotonic()
    if delay > 0:
        self._stop_event.wait(delay)
