# core/processing/temporal_denoise.py — усереднення кадру з вирівняними сусідами
def _filter(self, index):
    center = self._frames[index]
    array = center.get() if self.gpu else center
    height, width = array.shape[:2]
    if self._grid is None or self._grid_size != (width, height):
        xs, ys = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        grid = np.dstack((xs, ys))
        self._grid = cv2.UMat(grid) if self.gpu else grid
        self._grid_size = (width, height)
    # Рівень шуму оновлюється періодично і згладжується
    if self._sigma is None or self._filtered % _SIGMA_INTERVAL == 0:
        sigma = estimate_noise_sigma(array)
        self._sigma = sigma if self._sigma is None else (
            _SIGMA_SMOOTHING * self._sigma + (1 - _SIGMA_SMOOTHING) * sigma
        )
    self._filtered += 1
    lut = self._weights_lut(self._falloff * max(self._sigma, _MIN_SIGMA))
    flow_width = width // 2 if width > _FULL_RES_FLOW_MAX_WIDTH else width

    # addWeighted(x, 1, x, 0) — перетворення uint8 → float32, що працює і з UMat
    total = cv2.addWeighted(center, 1.0, center, 0.0, 0.0, dtype=cv2.CV_32F)
    weight_sum = None
    first = max(0, index - self.radius)
    last = min(len(self._frames), index + self.radius + 1)
    for other in range(first, last):
        if other == index:
            continue
        # Сусід вирівнюється за оптичним потоком і отримує вагу за схожістю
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
