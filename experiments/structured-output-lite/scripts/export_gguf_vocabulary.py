"""Extract a vocabulary-only GGUF for preflight checks before weights finish downloading."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import gguf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("expected_full_size", type=int)
    parser.add_argument("vocabulary_gguf", type=Path)
    parser.add_argument("header_report", type=Path)
    args = parser.parse_args()
    with args.prefix.open("rb") as source, tempfile.TemporaryFile(dir=args.vocabulary_gguf.parent) as sparse:
        header = source.read(48 * 1024**2)
        sparse.write(header)
        sparse.truncate(args.expected_full_size)
        sparse.flush()
        reader = gguf.GGUFReader(f"/proc/self/fd/{sparse.fileno()}")
        if reader.data_offset > len(header):
            raise ValueError("Downloaded prefix does not cover the full GGUF header")
        arch = reader.fields["general.architecture"].contents()
        info = {"architecture": arch, "alignment": int(reader.alignment), "tensor_count": len(reader.tensors),
                "data_offset": int(reader.data_offset), "declared_file_size": args.expected_full_size,
                "header_sha256": sha256(header[:reader.data_offset]).hexdigest()}
        inventory = {"metadata": {}, "tensors": [], "summary": info}
        output = gguf.GGUFWriter(args.vocabulary_gguf, arch)
        for name, field in reader.fields.items():
            if not name.startswith(("tokenizer.", "general.", f"{arch}.")) or name == "general.architecture":
                continue
            kind = field.types[0]
            subtype = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
            value = field.contents()
            output.add_key_value(name, value, kind, sub_type=subtype)
            inventory["metadata"][name] = {"entries": len(value)} if isinstance(value, list) and len(value) > 256 else value
        for tensor in reader.tensors:
            inventory["tensors"].append({"name": tensor.name, "ggml_shape": [int(dim) for dim in tensor.shape],
                                         "quantization": tensor.tensor_type.name, "offset": int(tensor.data_offset),
                                         "bytes": int(tensor.n_bytes)})
        output.write_header_to_file()
        output.write_kv_data_to_file()
        output.write_ti_data_to_file()
        output.close()
        args.header_report.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
