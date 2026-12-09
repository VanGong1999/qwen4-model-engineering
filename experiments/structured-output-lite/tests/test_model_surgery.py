import json

import gguf
import numpy as np
import pytest

from model_surgery import ARCH, EXPERT_COUNT, EXPERT_USED, open_model, prune, selection, verify


def make_model(directory):
    directory.mkdir()
    file = directory / "base.gguf"
    writer = gguf.GGUFWriter(file, ARCH, split_max_tensors=5)
    writer.add_uint32(EXPERT_COUNT, 4)
    writer.add_uint32(EXPERT_USED, 2)
    writer.add_custom_alignment(64)
    rng = np.random.default_rng(17)
    qtype = gguf.GGMLQuantizationType.Q8_0
    writer.add_tensor("blk.0.ffn_gate_inp.weight", rng.random((4, 32), dtype=np.float32))
    for name in ("up", "gate", "down"):
        data = gguf.quantize(rng.random((4, 5, 32), dtype=np.float32), qtype)
        writer.add_tensor(f"blk.0.ffn_{name}_exps.weight", data, raw_dtype=qtype)
    writer.add_tensor("blk.0.ffn_up_shexp.weight", rng.random((5, 32), dtype=np.float32))
    writer.add_tensor("token_embd_ple.weight", rng.random((5, 32), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return directory / "base-00001-of-00002.gguf"


def write_selection(path, indices):
    path.write_text(json.dumps({"source_expert_count": 4, "top_k": 2, "keep_count": len(indices),
                                "layers": {"0": [{"source": item, "destination": position}
                                                  for position, item in enumerate(indices)]}}))


def test_shards_and_quantized_expert_bytes(tmp_path):
    first = make_model(tmp_path / "input")
    model = open_model(first)
    choice = tmp_path / "choice.json"
    write_selection(choice, [1, 3])
    keep, width = selection(choice, model)
    dest = tmp_path / "pruned"
    result = prune(model, dest, keep, width, reserve=0)
    new_model = open_model(result)
    assert new_model[0][1].alignment == 64
    assert new_model[1][0].samefile(model[1][0])
    assert len(verify(model, new_model, keep, width)["verified"]) == 6
    with result.open("r+b") as file:
        file.seek(new_model[0][1].tensors[0].data_offset)
        current = file.read(1)
        file.seek(-1, 1)
        file.write(bytes((current[0] ^ 1,)))
    with pytest.raises(ValueError, match="payload differs"):
        verify(model, open_model(result), keep, width)


def test_reject_unsafe_keep_indices(tmp_path):
    model = open_model(make_model(tmp_path / "input"))
    choice = tmp_path / "choice.json"
    for indices in ([1], [1, 1], [3, 4], [2, 1]):
        write_selection(choice, indices)
        with pytest.raises(ValueError):
            selection(choice, model)


def test_streamed_payload_preserves_alignment(tmp_path):
    from model_surgery import write_shard

    model = open_model(make_model(tmp_path / "input"))
    choice = tmp_path / "choice.json"
    write_selection(choice, [0, 2])
    keep, width = selection(choice, model)
    source, reader = model[0]
    destination = tmp_path / source.name
    write_shard(reader, destination, keep, width, source, True, 0)
    (tmp_path / model[1][0].name).hardlink_to(model[1][0])
    assert len(verify(model, open_model(destination), keep, width)["verified"]) == 6


def test_xfs_clone_copies_quantized_ranges(tmp_path, monkeypatch):
    import model_surgery

    file = tmp_path / "ref.gguf"
    writer = gguf.GGUFWriter(file, ARCH)
    writer.add_uint32(EXPERT_COUNT, 8)
    writer.add_uint32(EXPERT_USED, 2)
    writer.add_custom_alignment(4096)
    rng = np.random.default_rng(13)
    qtype = gguf.GGMLQuantizationType.Q8_0
    writer.add_tensor("blk.0.ffn_gate_inp.weight", rng.random((8, 512), dtype=np.float32))
    for name in ("up", "gate", "down"):
        payload = gguf.quantize(rng.random((8, 128, 512), dtype=np.float32), qtype)
        writer.add_tensor(f"blk.0.ffn_{name}_exps.weight", payload, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    if not model_surgery.can_clone(file, tmp_path):
        pytest.skip("Requires a Linux filesystem with FICLONERANGE")

    cloned = []
    ioctl = model_surgery.fcntl.ioctl

    def observe(fd, request, data):
        result = ioctl(fd, request, data)
        if request == 0x4020940D:
            cloned.append(data)
        return result

    monkeypatch.setattr(model_surgery.fcntl, "ioctl", observe)
    source = open_model(file)
    keep = {0: [0, 2, 4, 7]}
    dest = prune(source, tmp_path / "cloned", keep, 4, reserve=0)
    assert len(cloned) > 3
    report = verify(source, open_model(dest), keep, 4)
    assert len(report["verified"]) == 4


def test_ple_embedding_is_classified_as_ple():
    from model_surgery import tensor_category

    assert tensor_category("per_layer_token_embd.weight") == "ple"
    assert tensor_category("blk.1.ple_key.weight") == "ple"
    assert tensor_category("blk.0.ssm_dt.bias") == "attention"
    assert tensor_category("blk.0.ffn_up_exps.weight") == "routed"
