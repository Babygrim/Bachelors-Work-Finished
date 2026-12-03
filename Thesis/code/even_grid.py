# core/models/onnx_realesrganer.py — вибір рівномірної сітки фрагментів
def _even_grid(frame_size, pad, multiple, fits):
    """Найменша кількість однакових фрагментів, вхід яких проходить перевірку fits."""
    width, height = frame_size

    def round_up(value):
        return -(-int(value) // multiple) * multiple

    for count in range(1, _MAX_GRID_TILES + 1):
        best = None
        for cols in range(1, count + 1):
            if count % cols:
                continue
            rows = count // cols
            io_w = round_up(-(-width // cols) + 2 * pad) if cols > 1 else round_up(width)
            io_h = round_up(-(-height // rows) + 2 * pad) if rows > 1 else round_up(height)
            if fits(io_w, io_h) and (best is None or io_w * io_h < best[2] * best[3]):
                tile_w = -(-width // cols) if cols > 1 else io_w
                tile_h = -(-height // rows) if rows > 1 else io_h
                best = (tile_w, tile_h, io_w, io_h)
        if best is not None:
            return best
    return None
