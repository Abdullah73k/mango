#!/usr/bin/env python3
"""
Convert dynamic-shape FP32 ONNX models into 1-partition Apple Neural Engine (ANE)
ready static-shape FP16 ONNX models (preserving FP32 I/O via keep_io_types=True).

Pipeline per model:
  1. Freeze dynamic input dimensions to [1, 3, H, W] & clear stale dynamic value_info.
  2. Run ORT ORT_ENABLE_BASIC (CPU EP) to constant-fold dynamic Shape/Gather/Slice
     subgraphs AND inline ONNX function ops like MobileNetV3 HardSwish -> HardSigmoid+Mul.
  3. Replace static ONNX Flatten with exact static Reshape([d0, d1]) so CoreML EP
     MLProgram collapses the entire graph into 1 partition (100% CoreML).
  4. Convert compute weights/ops to FP16 with keep_io_types=True so Apple CoreML
     MLProgram dispatches 97.5%–100% of ops to MLNeuralEngineComputeDevice (ANE)
     while keeping standard float32 I/O tensors for c/ort_shim.c.
  5. Attach a strictly alphanumeric (<64 char) COREML_CACHE_KEY metadata property
     so ORT ModelCacheDirectory hits warm cache (~36–47 ms startup).
"""
import argparse
import os
import pathlib
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
from onnxconverter_common import float16
import onnxruntime as ort

DEFAULT_MODELS = {
    "anime_rating_mnv3_v1_384": (
        os.path.expanduser("~/.cache/mango/models/anime_rating_mnv3_v1_384.onnx"),
        [1, 3, 384, 384],
    ),
    "booru_yolov8s_aa11": (
        os.path.expanduser("~/.cache/mango/models/booru_yolov8s_aa11.onnx"),
        [1, 3, 640, 640],
    ),
    "nevermore_v2_big_640": (
        os.path.expanduser("~/.cache/mango/models/nevermore_v2_big_640.onnx"),
        [1, 3, 640, 640],
    ),
    "marco_balloon_v8n_480": (
        os.path.expanduser("~/.cache/mango/models/marco_balloon_v8n_480.onnx"),
        [1, 3, 480, 480],
    ),
    "manga109_yolo11n": (
        os.path.expanduser("~/.cache/mango/models/manga109_yolo11n.onnx"),
        [1, 3, 640, 640],
    ),
}


def _static_shape(vi):
    t = vi.type.tensor_type
    if not t.HasField("shape"):
        return None
    dims = []
    for d in t.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            dims.append(d.dim_value)
        else:
            return None
    return dims


def _replace_static_flatten(model: onnx.ModelProto) -> int:
    shape_map = {}
    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        s = _static_shape(vi)
        if s is not None:
            shape_map[vi.name] = s
    replaced = 0
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "Flatten":
            continue
        out_name = node.output[0]
        if out_name not in shape_map:
            continue
        target = np.array(shape_map[out_name], dtype=np.int64)
        init_name = f"__static_reshape_from_flatten_{idx}"
        model.graph.initializer.append(numpy_helper.from_array(target, name=init_name))
        new_node = helper.make_node(
            "Reshape",
            inputs=[node.input[0], init_name],
            outputs=[out_name],
            name=(node.name or f"Reshape_{idx}") + "_from_Flatten",
        )
        model.graph.node[idx].CopyFrom(new_node)
        replaced += 1
    return replaced


def _set_cache_key(model: onnx.ModelProto, key: str):
    clean = "".join(ch for ch in key if ch.isalnum())[:60]
    existing = {p.key: p for p in model.metadata_props}
    if "COREML_CACHE_KEY" in existing:
        existing["COREML_CACHE_KEY"].value = clean
    else:
        p = model.metadata_props.add()
        p.key = "COREML_CACHE_KEY"
        p.value = clean


def convert_model(src_path: str, dst_path: str, input_shape: list[int], fp16: bool = True):
    model = onnx.load(src_path)
    init_names = {i.name for i in model.graph.initializer}
    real_inputs = [i for i in model.graph.input if i.name not in init_names]
    assert len(real_inputs) == 1, f"Expected single input, got {len(real_inputs)}"

    # 1. Freeze input dimensions
    for d, v in zip(real_inputs[0].type.tensor_type.shape.dim, input_shape):
        d.ClearField("dim_param")
        d.dim_value = int(v)
    del model.graph.value_info[:]
    for o in model.graph.output:
        if o.type.tensor_type.HasField("shape"):
            o.type.tensor_type.ClearField("shape")
    model = shape_inference.infer_shapes(model, check_type=True, strict_mode=False, data_prop=True)

    # 2. Constant-fold dynamic shape chains & inline HardSwish via ORT_ENABLE_BASIC
    tmp_raw = dst_path + ".raw.tmp"
    tmp_fold = dst_path + ".fold.tmp"
    onnx.save(model, tmp_raw)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = tmp_fold
    _ = ort.InferenceSession(tmp_raw, sess_options=so, providers=["CPUExecutionProvider"])
    os.remove(tmp_raw)

    # 3. Shape inference + Flatten -> Reshape
    folded = onnx.load(tmp_fold)
    os.remove(tmp_fold)
    del folded.graph.value_info[:]
    folded = shape_inference.infer_shapes(folded, check_type=True, strict_mode=False, data_prop=True)
    if _replace_static_flatten(folded) > 0:
        del folded.graph.value_info[:]
        folded = shape_inference.infer_shapes(folded, check_type=True, strict_mode=False, data_prop=True)

    # 4. FP16 conversion (keep_io_types=True keeps float32 inputs/outputs)
    if fp16:
        folded = float16.convert_float_to_float16(
            folded,
            keep_io_types=True,
            min_positive_val=1e-7,
            max_finite_val=1e4,
            disable_shape_infer=False,
        )
        del folded.graph.value_info[:]
        folded = shape_inference.infer_shapes(folded, check_type=True, strict_mode=False, data_prop=True)

    # 5. Strictly alphanumeric COREML_CACHE_KEY (<64 chars)
    stem = pathlib.Path(dst_path).stem
    tag = f"{stem}{'x'.join(map(str, input_shape))}{'fp16' if fp16 else 'fp32'}v1"
    _set_cache_key(folded, tag)
    onnx.save(folded, dst_path)
    return len(folded.graph.node), round(os.path.getsize(dst_path) / (1024 * 1024), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--fp32", action="store_true", help="Emit static FP32 instead of static FP16")
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "static_fp32" if args.fp32 else "static_fp16"
    for name, (src, shape) in DEFAULT_MODELS.items():
        if not os.path.exists(src):
            print(f"SKIP {name}: missing {src}")
            continue
        dst = str(out_dir / f"{name}_{suffix}.onnx")
        nodes, mb = convert_model(src, dst, shape, fp16=not args.fp32)
        print(f"OK {name:20s} -> {dst} ({nodes} nodes, {mb} MB)")


if __name__ == "__main__":
    main()
