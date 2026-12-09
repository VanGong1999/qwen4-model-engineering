"""Inspect, prune and verify Qwen4 split GGUFs while keeping quantized bytes intact."""

import argparse
import csv
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for relative in ("third_party/llama.cpp/gguf-py", "third_party/moep/src"):
    sys.path.insert(0, str(ROOT / relative))

import gguf
from moep.gguf_prune import EXPERT_TENSOR

ARCH = "qwen4exp"
EXPERT_COUNT = f"{ARCH}.expert_count"
EXPERT_USED = f"{ARCH}.expert_used_count"
ALIGNMENT = "general.alignment"
LAYER = re.compile(r"^blk\.(\d+)\.(.*)$")
SHARD = re.compile(r"(.*)-00001-of-(\d{5})\.gguf$")
FREE_RESERVE = 15 * 1024**3


def field(reader, name, default=None):
    value = reader.fields.get(name)
    return default if value is None else value.contents()


def shard_paths(first):
    first = Path(first)
    match = SHARD.fullmatch(first.name)
    if match is None:
        return [first]
    stem, total = match.groups()
    return [first.with_name(f"{stem}-{number:05d}-of-{total}.gguf") for number in range(1, int(total) + 1)]


def open_model(first):
    result = []
    seen = set()
    paths = shard_paths(first)
    for number, path in enumerate(paths):
        reader = gguf.GGUFReader(path)
        if reader.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError(f"{path}: expected little-endian GGUF")
        if len(paths) > 1 and (
            field(reader, "split.no") != number or field(reader, "split.count") != len(paths)
        ):
            raise ValueError(f"{path}: invalid shard numbering")
        previous_end = reader.data_offset
        for tensor in sorted(reader.tensors, key=lambda item: item.data_offset):
            if (
                tensor.name in seen
                or (tensor.data_offset - reader.data_offset) % reader.alignment
                or tensor.data_offset < previous_end
                or tensor.data_offset + tensor.n_bytes > reader.data.size
            ):
                raise ValueError(f"{path}: invalid tensor layout at {tensor.name}")
            seen.add(tensor.name)
            previous_end = tensor.data_offset + tensor.n_bytes
        result.append((path, reader))
    if len(paths) > 1 and any(field(reader, "split.tensors.count") != len(seen) for _, reader in result):
        raise ValueError("Model shard tensor count disagrees with inventory")
    if field(result[0][1], "general.architecture") != ARCH:
        raise ValueError(f"Expected {ARCH}")
    return result


def expert_inventory(model):
    reader = model[0][1]
    count = int(field(reader, EXPERT_COUNT))
    used = int(field(reader, EXPERT_USED))
    if not 0 < used <= count:
        raise ValueError("Invalid expert metadata")
    layers = {}
    for _, shard in model:
        for tensor in shard.tensors:
            match = EXPERT_TENSOR.fullmatch(tensor.name)
            if match:
                layer, name = int(match[1]), match[2]
                if tensor.data.shape[0] != count:
                    raise ValueError(f"{tensor.name}: expert axis differs from metadata")
                layers.setdefault(layer, set()).add(name)
                continue
            match = LAYER.fullmatch(tensor.name)
            if match and (
                ("_exps" in match[2] and "_shexp" not in match[2])
                or match[2].startswith(("exp_probs", "ffn_gate_inp."))
            ):
                raise ValueError(f"Unclassified expert tensor {tensor.name}")
    if not layers:
        raise ValueError("Missing expert tensors")
    for layer, names in layers.items():
        required = {"ffn_gate_inp.weight", "ffn_down_exps.weight"}
        separate = {"ffn_up_exps.weight", "ffn_gate_exps.weight"}
        fused = "ffn_gate_up_exps.weight" in names
        if not names >= required or fused == bool(names & separate) or (not fused and not names >= separate):
            raise ValueError(f"Layer {layer}: incomplete or ambiguous expert projection inventory")
    return count, used, layers


def tensor_category(name):
    if EXPERT_TENSOR.fullmatch(name):
        return "routed"
    if name == "per_layer_token_embd.weight" or "ple" in name:
        return "ple"
    if "shexp" in name:
        return "shared"
    if (layer := LAYER.fullmatch(name)) and layer[2].startswith(("attn_", "ssm_", "hc_attn_")):
        return "attention"
    return "other"


def inspect(model, destination):
    count, used, layers = expert_inventory(model)
    destination.mkdir(parents=True, exist_ok=True)
    metadata = []
    breakdown = Counter()
    parameters = Counter()
    with (destination / "tensor_inventory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("shard", "tensor", "shape_ggml", "quantization", "offset", "bytes", "expert_axis_ggml"))
        for path, reader in model:
            if ALIGNMENT in reader.fields and reader.data_offset % reader.alignment:
                raise ValueError(f"{path}: misaligned data start")
            values = {}
            for name in reader.fields:
                value = field(reader, name)
                values[name] = {"entries": len(value)} if isinstance(value, list) and len(value) > 256 else value
            metadata.append({"shard": path.name, "file_bytes": path.stat().st_size, "data_start": int(reader.data_offset),
                             "alignment": int(reader.alignment), "fields": values})
            for tensor in reader.tensors:
                expert = EXPERT_TENSOR.fullmatch(tensor.name) is not None
                category = tensor_category(tensor.name)
                breakdown[category] += int(tensor.n_bytes)
                parameters[category] += math.prod(int(dim) for dim in tensor.shape)
                writer.writerow((path.name, tensor.name, "x".join(map(str, tensor.shape)), tensor.tensor_type.name,
                                 tensor.data_offset, tensor.n_bytes, len(tensor.shape) - 1 if expert else ""))
    save_json(destination / "gguf_metadata.json", metadata)
    save_json(destination / "model_size_breakdown.json", {
        "expert_count": count, "top_k": used, "expert_layers": sorted(layers),
        "tensor_bytes": dict(breakdown), "stored_elements": dict(parameters),
        "file_bytes": sum(row["file_bytes"] for row in metadata),
    })


def selection(path, model):
    source_count, top_k, layers = expert_inventory(model)
    data = json.loads(Path(path).read_text())
    if data["source_expert_count"] != source_count or data["top_k"] != top_k:
        raise ValueError("Selection metadata differs from model")
    keep = {int(layer): [item["source"] for item in entries] for layer, entries in data["layers"].items()}
    if set(keep) != set(layers):
        raise ValueError("Selection must cover every expert-bearing layer")
    width = data["keep_count"]
    if not top_k <= width <= source_count:
        raise ValueError("Selection width violates Top-K or original expert count")
    for layer, experts in keep.items():
        entries = data["layers"][str(layer)]
        if len(experts) != width or any(type(index) is not int for index in experts):
            raise ValueError(f"Layer {layer}: invalid expert selection")
        if experts != sorted(set(experts)) or experts[0] < 0 or experts[-1] >= source_count:
            raise ValueError(f"Layer {layer}: invalid source indices")
        if [item["destination"] for item in entries] != list(range(width)):
            raise ValueError(f"Layer {layer}: invalid destination indices")
    return keep, width


def rewritten(reader):
    return EXPERT_COUNT in reader.fields or any(EXPERT_TENSOR.fullmatch(tensor.name) for tensor in reader.tensors)


def write_shard(reader, destination, keep, width, source, use_reflink, reserve):
    writer = gguf.GGUFWriter(destination, ARCH, endianess=reader.endianess)
    writer.data_alignment = reader.alignment
    if "general.architecture" not in reader.fields:
        writer.kv_data[0].pop("general.architecture")
    for name, item in reader.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        value_type = item.types[0]
        subtype = item.types[-1] if value_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(name, width if name == EXPERT_COUNT else item.contents(), value_type, sub_type=subtype)
    for tensor in reader.tensors:
        match = EXPERT_TENSOR.fullmatch(tensor.name)
        shape = tensor.data.shape
        size = tensor.n_bytes
        if match:
            size = size // shape[0] * width
            shape = (width, *shape[1:])
        writer.add_tensor_info(tensor.name, shape, tensor.data.dtype, size, tensor.tensor_type)
    try:
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        if not use_reflink:
            for tensor in reader.tensors:
                match = EXPERT_TENSOR.fullmatch(tensor.name)
                payload = np.take(tensor.data, keep[int(match[1])], axis=0) if match else tensor.data
                writer.write_tensor_data(payload, tensor_endianess=reader.endianess)
    finally:
        writer.close()

    if use_reflink:
        write_reflink_payload(source, destination, reader, keep, reserve)


def aligned(offset, block):
    return (offset + block - 1) // block * block


def can_clone(source, directory):
    if not sys.platform.startswith("linux") or source.stat().st_dev != directory.stat().st_dev:
        return False
    try:
        with source.open("rb") as original, tempfile.TemporaryFile(dir=directory) as target:
            fcntl.ioctl(target.fileno(), 0x4020940D, struct.pack("=qQQQ", original.fileno(), 0, 4096, 0))
    except OSError:
        return False
    return True


def copy_bytes(source, target, old_offset, new_offset, length):
    while length:
        block = os.pread(source, min(length, 8 * 1024**2), old_offset)
        if not block:
            raise OSError("Source tensor ended early")
        view = memoryview(block)
        while view:
            count = os.pwrite(target, view, new_offset)
            if count <= 0:
                raise OSError("Short tensor write")
            new_offset += count
            view = view[count:]
        old_offset += len(block)
        length -= len(block)


def clone_range(source, target, old_offset, new_offset, length, block, reserve):
    prefix = min((-old_offset) % block, length)
    middle = (length - prefix) // block * block
    if old_offset % block == new_offset % block and middle:
        try:
            fcntl.ioctl(target, 0x4020940D,
                        struct.pack("=qQQQ", source, old_offset + prefix, middle, new_offset + prefix))
        except OSError as error:
            if error.errno not in (errno.EINVAL, errno.EOPNOTSUPP, errno.EXDEV):
                raise
        else:
            copy_bytes(source, target, old_offset, new_offset, prefix)
            tail = prefix + middle
            copy_bytes(source, target, old_offset + tail, new_offset + tail, length - tail)
            return
    available = os.fstatvfs(target)
    if available.f_bavail * available.f_frsize < aligned(length, block) + reserve:
        raise OSError("Insufficient disk for copying an unshareable tensor range")
    copy_bytes(source, target, old_offset, new_offset, length)


def write_reflink_payload(source, destination, reader, keep, reserve):
    with source.open("rb") as original, destination.open("r+b") as target:
        output = aligned(destination.stat().st_size, reader.alignment)
        block = os.fstatvfs(target.fileno()).f_frsize
        for tensor in reader.tensors:
            match = EXPERT_TENSOR.fullmatch(tensor.name)
            if match:
                row = tensor.n_bytes // tensor.data.shape[0]
                runs = ([index for _, index in run] for _, run in groupby(
                    enumerate(keep[int(match[1])]), key=lambda pair: pair[1] - pair[0]))
                spans = ((tensor.data_offset + indices[0] * row, len(indices) * row) for indices in runs)
            else:
                spans = ((tensor.data_offset, tensor.n_bytes),)
            for offset, length in spans:
                clone_range(original.fileno(), target.fileno(), offset, output, length, block, reserve)
                output += length
            output = aligned(output, reader.alignment)
        target.truncate(output)


def digest(array, indices=None):
    checksum = hashlib.sha256()
    if indices is None:
        view = memoryview(array).cast("B")
        for offset in range(0, len(view), 16 * 1024**2):
            checksum.update(view[offset:offset + 16 * 1024**2])
    else:
        for index in indices:
            checksum.update(memoryview(array[index:index + 1]).cast("B"))
    return checksum.hexdigest()


def verify(model, output, keep, width):
    if len(model) != len(output):
        raise ValueError("Shard counts differ")
    _, top_k, base_layers = expert_inventory(model)
    out_count, out_top_k, out_layers = expert_inventory(output)
    if (out_count, out_top_k, out_layers) != (width, top_k, base_layers):
        raise ValueError("Output expert configuration mismatch")
    verified = []
    for (src_path, source), (dst_path, written) in zip(model, output):
        if source.alignment != written.alignment or set(source.fields) != set(written.fields):
            raise ValueError("GGUF metadata layout mismatch")
        for name, item in source.fields.items():
            expected = width if name == EXPERT_COUNT else item.contents()
            if item.types != written.fields[name].types or expected != field(written, name):
                raise ValueError(f"GGUF metadata differs at {name}")
        if os.path.samefile(src_path, dst_path):
            verified.append({"shard": dst_path.name, "identity": "same inode", "tensors": len(source.tensors)})
            continue
        if len(source.tensors) != len(written.tensors):
            raise ValueError("Shard tensor count differs")
        for before, after in zip(source.tensors, written.tensors):
            match = EXPERT_TENSOR.fullmatch(before.name)
            indices = keep[int(match[1])] if match else None
            shape = tuple(before.shape[:-1]) + (width,) if match else tuple(before.shape)
            if before.name != after.name or before.tensor_type != after.tensor_type or shape != tuple(after.shape):
                raise ValueError(f"Output tensor metadata differs for {before.name}")
            checksum = digest(before.data, indices)
            if checksum != digest(after.data):
                raise ValueError(f"Output payload differs for {before.name}")
            verified.append({"name": before.name, "sha256": checksum, "bytes": int(after.n_bytes),
                             "retained_experts": indices is not None})
    return {"keep_count": width, "top_k": top_k, "verified": verified}


def rewrite_size(path, reader, width):
    removed = 0
    for tensor in reader.tensors:
        if EXPERT_TENSOR.fullmatch(tensor.name):
            old_size = tensor.n_bytes
            new_size = old_size // tensor.data.shape[0] * width
            removed += aligned(old_size, reader.alignment) - aligned(new_size, reader.alignment)
    return int(path.stat().st_size - removed)


def prune(model, destination, keep, width, reserve, charge_shared=False):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    modes = {path: can_clone(path, destination.parent) for path, reader in model if rewritten(reader)}
    required = sum(rewrite_size(path, reader, width) for path, reader in model
                   if path in modes and (charge_shared or not modes[path]))
    if shutil.disk_usage(destination.parent).free < required + reserve:
        raise OSError(f"Insufficient disk for a {required}-byte conservative budget plus reserve")
    with tempfile.TemporaryDirectory(prefix=".prune-", dir=destination.parent) as directory:
        stage = Path(directory)
        for path, reader in model:
            new_path = stage / path.name
            if rewritten(reader):
                write_shard(reader, new_path, keep, width, path, modes[path], reserve)
            else:
                os.link(path, new_path)
        output = open_model(stage / model[0][0].name)
        report = verify(model, output, keep, width)
        save_json(stage / "integrity.json", report)
        if shutil.disk_usage(destination.parent).free < reserve:
            raise OSError("Disk reserve fell below the configured limit")
        stage.rename(destination)
    return destination / model[0][0].name


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inspect", "prune", "verify"))
    parser.add_argument("base", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--reserve", type=int, default=FREE_RESERVE)
    parser.add_argument("--charge-shared", action="store_true",
                        help="Count shared reflink blocks against the logical project quota")
    args = parser.parse_args()
    model = open_model(args.base)
    if args.action == "inspect":
        inspect(model, args.destination)
        return
    if args.selection is None:
        parser.error("--selection is required")
    keep, width = selection(args.selection, model)
    if args.action == "prune":
        print(prune(model, args.destination, keep, width, args.reserve, args.charge_shared))
    else:
        print(json.dumps(verify(model, open_model(args.destination), keep, width), ensure_ascii=False))


if __name__ == "__main__":
    main()
