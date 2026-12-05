"""Fold image pre/post-processing into an ONNX super-resolution model.

The wrapped graph takes a uint8 BGR image (NHWC) and returns a uint8 BGR image (NHWC),
so normalisation, channel order, clipping and quantisation run on the GPU instead of
numpy. Results match the CPU implementation exactly (same float32 maths and rounding).
"""

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from core.config.constants import (
    INPUT_NAME,
    OUTPUT_NAME,
)


def _image_input(in_name, model_dtype):
    """Constants and nodes that turn the uint8 BGR NHWC graph input into the model's RGB NCHW input."""
    constants = [
        numpy_helper.from_array(np.asarray(np.float32(255.0)), "k_255"),
        numpy_helper.from_array(np.array([2, 1, 0], dtype=np.int64), "k_flip"),
    ]
    nodes = [
        helper.make_node("Cast", [INPUT_NAME], ["pre_f32"], to=TensorProto.FLOAT),
        helper.make_node("Div", ["pre_f32", "k_255"], ["pre_unit"]),
        helper.make_node("Gather", ["pre_unit", "k_flip"], ["pre_rgb"], axis=3),
        helper.make_node("Transpose", ["pre_rgb"], ["pre_nchw"], perm=[0, 3, 1, 2]),
    ]
    if model_dtype == TensorProto.FLOAT16:
        nodes.append(helper.make_node("Cast", ["pre_nchw"], [in_name], to=TensorProto.FLOAT16))
    else:
        nodes.append(helper.make_node("Identity", ["pre_nchw"], [in_name]))
    value = helper.make_tensor_value_info(INPUT_NAME, TensorProto.UINT8, [1, "height", "width", 3])
    return constants, nodes, value


def wrap_with_image_io(onnx_path):
    """Return serialized ONNX bytes of the model wrapped with uint8 BGR NHWC input/output."""
    model = onnx.load(onnx_path)
    graph = model.graph
    model_input = graph.input[0]
    model_output = graph.output[0]
    in_name, out_name = model_input.name, model_output.name
    model_dtype = model_input.type.tensor_type.elem_type  # FLOAT or FLOAT16
    raw_name = "sr_raw"

    # The original output tensor is produced by some node: redirect it to an internal name.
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

    post = [
        helper.make_node("Cast", [raw_name], ["post_f32"], to=TensorProto.FLOAT),
        helper.make_node("Clip", ["post_f32", "k_zero", "k_one"], ["post_clip"]),
        helper.make_node("Mul", ["post_clip", "k_255"], ["post_scaled"]),
        helper.make_node("Round", ["post_scaled"], ["post_round"]),
        helper.make_node("Cast", ["post_round"], ["post_u8"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["post_u8", "k_flip"], ["post_bgr"], axis=1),
        helper.make_node("Transpose", ["post_bgr"], [OUTPUT_NAME], perm=[0, 2, 3, 1]),
    ]

    new_output = helper.make_tensor_value_info(
        OUTPUT_NAME, TensorProto.UINT8, [1, "out_height", "out_width", 3]
    )
    # Inputs after the image (e.g. FBCNN's strength scalar) stay graph inputs; extra outputs are dropped.
    initializer_names = {init.name for init in graph.initializer}
    extra_inputs = [
        value for value in graph.input[1:] if value.name not in initializer_names
    ]

    nodes = list(pre) + list(graph.node) + list(post)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.input[:]
    graph.input.extend([new_input, *extra_inputs])
    del graph.output[:]
    graph.output.extend([new_output])
    # Stale shape annotations of the replaced tensors would conflict after the rewrite.
    del graph.value_info[:]
    return model.SerializeToString()


def branch_with_image_input(model, tensor_name, output_name="branch_out"):
    """Serialized ONNX of only the nodes `tensor_name` depends on, fed a uint8 BGR NHWC image.

    `model` (an onnx.ModelProto, modified in place) must compute the tensor from its first input
    alone. The tensor is returned as float32 under `output_name`; e.g. FBCNN's quality estimate
    without running its decoder.
    """
    graph = model.graph
    model_input = graph.input[0]
    producers = {name: index for index, node in enumerate(graph.node) for name in node.output}
    keep = set()
    pending = [tensor_name]
    while pending:
        index = producers.get(pending.pop())
        if index is not None and index not in keep:
            keep.add(index)
            pending.extend(graph.node[index].input)
    nodes = [node for index, node in enumerate(graph.node) if index in keep]
    used = {name for node in nodes for name in node.input}
    initializers = [init for init in graph.initializer if init.name in used]

    constants, pre, new_input = _image_input(model_input.name, model_input.type.tensor_type.elem_type)
    cast = helper.make_node("Cast", [tensor_name], [output_name], to=TensorProto.FLOAT)
    del graph.node[:]
    graph.node.extend([*pre, *nodes, cast])
    del graph.initializer[:]
    graph.initializer.extend([*initializers, *constants])
    del graph.input[:]
    graph.input.extend([new_input])
    del graph.output[:]
    graph.output.extend([helper.make_tensor_value_info(output_name, TensorProto.FLOAT, None)])
    del graph.value_info[:]
    return model.SerializeToString()
