# core/models/onnx_io.py — підготовка та відновлення формату кадру всередині графа моделі
def wrap_with_image_io(onnx_path):
    """Повертає модель ONNX із входом і виходом uint8 BGR NHWC."""
    model = onnx.load(onnx_path)
    graph = model.graph
    model_input = graph.input[0]
    model_output = graph.output[0]
    in_name, out_name = model_input.name, model_output.name
    model_dtype = model_input.type.tensor_type.elem_type  # FLOAT або FLOAT16
    raw_name = "sr_raw"

    # Вихід мережі перейменовується на внутрішній тензор
    for node in graph.node:
        for index, name in enumerate(node.output):
            if name == out_name:
                node.output[index] = raw_name

    def const(name, array):
        return numpy_helper.from_array(np.asarray(array), name)

    pre_constants, pre, new_input = _image_input(in_name, model_dtype)
    graph.initializer.extend([
        *pre_constants,
        const("k_zero", np.float32(0.0)),
        const("k_one", np.float32(1.0)),
    ])

    # Обмеження діапазону, ×255, округлення, uint8, RGB → BGR, NCHW → NHWC
    post = [
        helper.make_node("Cast", [raw_name], ["post_f32"], to=TensorProto.FLOAT),
        helper.make_node("Clip", ["post_f32", "k_zero", "k_one"], ["post_clip"]),
        helper.make_node("Mul", ["post_clip", "k_255"], ["post_scaled"]),
        helper.make_node("Round", ["post_scaled"], ["post_round"]),
        helper.make_node("Cast", ["post_round"], ["post_u8"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["post_u8", "k_flip"], ["post_bgr"], axis=1),
        helper.make_node("Transpose", ["post_bgr"], [OUTPUT_NAME], perm=[0, 2, 3, 1]),
    ]
