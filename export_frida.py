# SPDX-FileCopyrightText: 2026 Maksim Popkov
# SPDX-License-Identifier: Apache-2.0

"""Export both FRIDA prefill graphs and the original processor as one local snapshot."""

import argparse
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import onnx
import torch
from PIL import Image
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from frida_onnx import (
    IMAGE_INPUTS,
    OUTPUTS,
    TEXT_INPUTS,
    FridaPrefill,
    causal_convolution,
    recurrent_prefill,
    single_image_attention,
)

REVISION = "bb08c032dd20ce5612ec644a989f90097574aac0"
OPSET = 20
WEIGHTS = "weights.data"
OUTPUT_SHAPES = ((1, 2048), (1, "seq_len", 128))
SNAPSHOT_FILES = (
    "config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "sentence_bert_config.json",
    "LICENSE",
    "LICENSE-Qwen",
)


SOURCE_HASHES = {
    "model.safetensors": "46618ed8f5f88e1fed873c645280c6f2ce680660b78455cf1ae0ff880b3ad142",
    "2_Dense/model.safetensors": "886895fb647e38ae610fbdf142e35fb931f3c4c0bd7acd65f6e927319e677bb9",
    "tokenizer.json": "b489eb2c3f01a9aa4444274bb1a1e09636a646557dc960c80f4af6c5bcd60b09",
}


def verify_source(source):
    for name in SNAPSHOT_FILES:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    for name, expected in SOURCE_HASHES.items():
        with (source / name).open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{name} does not match checkpoint {REVISION}")


def load_reference(source):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        str(source),
        device="cpu",
        local_files_only=True,
        model_kwargs={"dtype": torch.float32, "attn_implementation": "eager"},
    ).eval()


def export_graph(model, inputs, names, path):
    dynamic = {
        "input_ids": {1: "seq_len"},
        "attention_mask": {1: "seq_len"},
        "multivector_embeddings": {1: "seq_len"},
    }
    if "pixel_values" in names:
        dynamic["pixel_values"] = {0: "num_patches"}
    # Leave large parameters as inputs during tracing. The protobuf never needs to hold their bytes.
    with (
        patch.object(qwen, "torch_chunk_gated_delta_rule", recurrent_prefill),
        patch.object(qwen, "causal_conv1d_fn", causal_convolution),
        patch.object(qwen.Qwen3_5VisionAttention, "forward", single_image_attention),
    ):
        torch.onnx.export(
            model,
            tuple(inputs[name] for name in names),
            str(path),
            input_names=list(names),
            output_names=list(OUTPUTS),
            dynamic_axes=dynamic,
            opset_version=OPSET,
            dynamo=False,
            export_params=False,
            do_constant_folding=False,
        )


def type_loop_sequences(graph):
    # The legacy exporter can omit the element type of a Loop's initial empty sequence.
    for node in graph.node:
        if node.op_type != "Loop":
            continue
        body = next(
            attribute.g for attribute in node.attribute if attribute.name == "body"
        )
        for initial, updated in zip(body.input[2:], body.output[1:]):
            if initial.type.HasField(
                "sequence_type"
            ) and not initial.type.sequence_type.elem_type.WhichOneof("value"):
                initial.type.CopyFrom(updated.type)


def externalize(path, names, state, stream, written, output_shapes):
    model = onnx.load(path, load_external_data=False)
    type_loop_sequences(model.graph)
    parameters = [item for item in model.graph.input if item.name not in names]
    for item in parameters:
        name = item.name
        values = state[name].detach().cpu().contiguous().numpy()
        if name not in written:
            padding = -stream.tell() % 65_536
            stream.write(b"\0" * padding)
            written[name] = stream.tell()
            stream.write(memoryview(values).cast("B"))
        tensor = model.graph.initializer.add()
        tensor.name = name
        tensor.data_type = onnx.helper.np_dtype_to_tensor_dtype(values.dtype)
        tensor.dims.extend(values.shape)
        tensor.data_location = onnx.TensorProto.EXTERNAL
        for key, value in (
            ("location", WEIGHTS),
            ("offset", written[name]),
            ("length", values.nbytes),
        ):
            entry = tensor.external_data.add()
            entry.key = key
            entry.value = str(value)
        model.graph.input.remove(item)
    for value, shape in zip(model.graph.output, output_shapes, strict=True):
        value.CopyFrom(
            onnx.helper.make_tensor_value_info(
                value.name, onnx.TensorProto.FLOAT, shape
            )
        )
    model.metadata_props.add(key="frida_source_revision", value=REVISION)
    onnx.save_model(model, path)


@torch.no_grad()
def export_snapshot(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    verify_source(source)
    reference = load_reference(source)
    model = FridaPrefill(
        reference[0].model, torch.nn.Sequential(*list(reference.children())[1:5])
    ).eval()
    examples = (
        ("text", "Как найти нужную страницу?", TEXT_INPUTS),
        ("image", Image.new("RGB", (256, 256)), IMAGE_INPUTS),
    )
    with TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "snapshot"
        staging.mkdir()
        state = model.state_dict()
        written = {}
        with (staging / WEIGHTS).open("wb") as stream:
            for modality, example, names in examples:
                path = staging / f"{modality}.onnx"
                print(f"Exporting {modality}", flush=True)
                export_graph(model, reference.preprocess([example]), names, path)
                externalize(path, names, state, stream, written, OUTPUT_SHAPES)
        for modality, _, _ in examples:
            onnx.checker.check_model(str(staging / f"{modality}.onnx"))
        for name in SNAPSHOT_FILES:
            shutil.copyfile(source / name, staging / name)
        staging.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help=f"Local snapshot of the original FRIDA at {REVISION}"
    )
    parser.add_argument(
        "destination",
        type=Path,
        help="New directory for both graphs and shared weights",
    )
    args = parser.parse_args()
    export_snapshot(args.source, args.destination)


if __name__ == "__main__":
    main()
