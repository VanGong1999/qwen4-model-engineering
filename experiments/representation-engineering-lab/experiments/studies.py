"""Ten experiments. All executable interventions use fresh toy tensors."""
import csv
from collections import Counter
import json
from pathlib import Path
import resource
import sys

import torch
from torch import nn
from torch.nn import functional as F

from src.evaluation import authorize_tool, paired_bootstrap, pareto_indices
from src.geometry import difference_of_means, kl_logits, orthogonal_projector, pca, project, symmetric_quantize, unit
from src.model import ActivationCapture, TinyTransformer


def observe(cfg, device):
    model = TinyTransformer(cfg).to(device).eval()
    tokens = torch.randint(cfg.vocab_size, (2, 12), device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
    points = model.observation_points()
    with ActivationCapture(points) as full:
        logits = model(tokens)
    with ActivationCapture(points, token=-1) as last:
        model(tokens)
    assert all(torch.equal(last.records[key]["value"], row["value"][:, -1])
               for key, row in full.records.items())
    assert not any(module._forward_hooks for module in points.values())
    records = {}
    for key, item in full.records.items():
        mean = item["value"].float().square().mean().sqrt().item()
        records[key] = {k: v for k, v in item.items() if k != "value"}
        records[key]["rms"] = mean
        print(f"{key:26} shape={item['shape']} stride={item['stride']} rms={mean:.5f}")
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss *= 1 if sys.platform == "darwin" else 1024
    memory = {
        "process_peak_rss_bytes": peak_rss,
        "snapshot_bytes_full": sum(row["source_bytes"] for row in records.values()),
        "snapshot_bytes_token": sum(r["value"].numel() * r["value"].element_size() for r in last.records.values()),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "cuda_baseline_allocated_bytes": before if device.type == "cuda" else None,
    }
    stats = {
        "tokens": tokens.cpu().tolist(), "parameters": sum(p.numel() for p in model.parameters()),
        "logits_shape": list(logits.shape), "greedy_token": logits[0, -1].argmax().item(),
        "observation_shapes": {name: row["shape"] for name, row in records.items()},
    }
    maps = {key: full.records[key]["value"][0].tolist() for key in
            ["embedding", "logits"] + [f"blocks.{i}.{stage}" for i in range(cfg.num_layers)
            for stage in ("attention", "mlp", "resid_post")]}
    return model, tokens, stats, {"activation": records, "memory": memory, "cleanup": True, "heatmaps": maps}


def direction_study(g):
    truth = unit(torch.randn(64, generator=g, dtype=torch.float64))
    rows = []
    for noise in (0.25, 0.75, 1.5, 3.0):
        for n in (8, 32, 128, 512):
            # Independent trials in the leading dimension. "n" is per group.
            formal = truth + noise * torch.randn(32, n, 64, generator=g, dtype=truth.dtype)
            casual = -truth + noise * torch.randn(32, n, 64, generator=g, dtype=truth.dtype)
            estimated = difference_of_means(formal, casual)
            cosine = (estimated * truth).sum(dim=-1).clamp(-1, 1)
            degrees = torch.rad2deg(cosine.acos())
            bounds = torch.quantile(degrees, torch.tensor([0.1, 0.9], dtype=degrees.dtype))
            rows.append({"samples_per_group": n, "noise": noise, "trials": len(cosine),
                         "cosine_mean": cosine.mean().item(), "angle_mean_deg": degrees.mean().item(),
                         "q10_deg": bounds[0].item(), "q90_deg": bounds[1].item()})
    f = truth + 0.75 * torch.randn(128, 64, generator=g, dtype=truth.dtype)
    c = -truth + 0.75 * torch.randn(128, 64, generator=g, dtype=truth.dtype)
    pooled = torch.cat([f, c])
    center = pooled.mean(dim=0)
    axes, variance = pca(pooled)
    return {"grid": rows, "pca_first_component_abs_cosine": abs((axes[0] * truth).sum().item()),
            "pca_top_variance_ratio": (variance[:2] / variance.sum()).tolist(),
            "pca_formal_2d": ((f[:32] - center) @ axes[:2].T).tolist(),
            "pca_casual_2d": ((c[:32] - center) @ axes[:2].T).tolist()}


def projection_study(g):
    rows = []
    for size in (2, 3, 64, 256):
        x = torch.randn(size, generator=g, dtype=torch.float64)
        v = unit(torch.randn(size, generator=g, dtype=torch.float64))
        for dtype in (torch.float32, torch.float64):
            xd, vd = x.to(dtype), v.to(dtype)
            parallel, perpendicular = project(xd, vd)
            projector = orthogonal_projector(vd)
            rank_one = torch.outer(vd, vd)
            row = {
                "dimensions": size, "dtype": str(dtype), "original_norm": xd.norm().item(),
                "parallel_norm": parallel.norm().item(), "perpendicular_norm": perpendicular.norm().item(),
                "orthogonality_error": abs((perpendicular @ vd).item()),
                "pythagoras_error": abs((xd.square().sum() - parallel.square().sum() - perpendicular.square().sum()).item()),
                "symmetry_error": (projector - projector.T).abs().max().item(),
                "idempotence_error": (projector @ projector - projector).abs().max().item(),
                "rank": int(torch.linalg.matrix_rank(projector)),
                "removed_rank": int(torch.linalg.matrix_rank(rank_one)),
                "selected_eigenvalues": torch.linalg.eigvalsh(projector)[[0, -1]].tolist(),
            }
            if size <= 3:
                row.update(x=xd.tolist(), direction=vd.tolist(), parallel=parallel.tolist(), perpendicular=perpendicular.tolist())
            rows.append(row)
    return {"checks": rows}


def steering_study(model, tokens, g):
    direction = unit(torch.randn(model.cfg.hidden_size, generator=g)).to(tokens.device)
    d = direction * 1.0
    with ActivationCapture({"last": model.blocks[-1].resid_post}, token=-1) as base:
        normal = model(tokens)[:, -1]
    initial = base.records["last"]["value"].to(tokens.device)
    rows = []
    for layer in (0, 1, model.cfg.num_layers-1):
        for alpha in (-4, -2, -1, 0, 1, 2, 4):
            def steer(_module, _args, output):
                change = output.clone()
                change[:, -1] += alpha * d
                return change

            handle = model.blocks[layer].resid_post.register_forward_hook(steer)
            try:
                with ActivationCapture({"last": model.blocks[-1].resid_post}, token=-1) as hook:
                    changed = model(tokens)[:, -1]
            finally:
                handle.remove()
            state = hook.records["last"]["value"].to(tokens.device)
            p, q = normal.softmax(-1), changed.softmax(-1)
            rows.append({
                "layer": layer, "alpha": alpha, "hidden_l2_change": (state - initial).norm(dim=-1).mean().item(),
                "hidden_cosine": F.cosine_similarity(state, initial).mean().item(),
                "logits_rms_change": (changed - normal).square().mean().sqrt().item(),
                "probability_total_variation": (0.5 * (q-p).abs().sum(-1)).mean().item(),
                "style_probe_probability": (state @ d).sigmoid().mean().item(),
                "non_target_conditional_tv": (0.5 * (changed[:, 2:].softmax(-1) - normal[:, 2:].softmax(-1)).abs().sum(-1)).mean().item(),
                "kl": kl_logits(normal, changed).mean().item(),
            })
    clean = torch.equal(model(tokens)[:, -1], normal)
    return {"sweep": rows, "baseline_restored": clean, "scope": "synthetic linear probe and untrained model"}


def weight_study(g):
    # No existing model instance is accepted by this experiment.
    layer = nn.Linear(8, 12, bias=True, dtype=torch.float64)
    weight, bias = layer.weight.detach().clone(), layer.bias.detach().clone()
    x = torch.randn(256, 8, generator=g, dtype=weight.dtype)
    u = unit(torch.randn(12, generator=g, dtype=weight.dtype))
    v = unit(torch.randn(8, generator=g, dtype=weight.dtype))
    left, right = orthogonal_projector(u), orthogonal_projector(v)
    rows = []
    original = x @ weight.T + bias
    for variant, w, b in (("original", weight, bias), ("output_left", left @ weight, left @ bias),
                          ("input_right", weight @ right, bias)):
        output = x @ w.T + b
        values = torch.linalg.svdvals(w)
        expected = original @ left if variant == "output_left" else (x @ right) @ weight.T + bias if variant == "input_right" else original
        rows.append({
            "variant": variant, "shape": list(w.shape), "rank": int(torch.linalg.matrix_rank(w)),
            "delta_rank": int(torch.linalg.matrix_rank(w-weight, atol=1e-12)),
            "frobenius": w.norm().item(), "max_identity_error": (output-expected).abs().max().item(),
            "singular_values": values.tolist(), "output_along_u_rms": (output @ u).square().mean().sqrt().item(),
            "output_norm_mean": output.norm(dim=-1).mean().item(),
            "output_norm_quantiles": torch.quantile(output.norm(dim=-1), torch.tensor([0.1,0.5,0.9], dtype=x.dtype)).tolist(),
        })
    return {"variants": rows, "input_annihilation_error": ((weight @ right) @ v).abs().max().item(),
            "original_layer_weights_unchanged": torch.equal(layer.weight, weight), "output_count": len(x)}


def kl_study():
    reference = torch.tensor([0.5, 0.0, 0.2, -0.3], dtype=torch.float64)
    axis = torch.tensor([1., -1., 0.2, 0.], dtype=reference.dtype)
    rows = []
    for t in (0.5, 1.0, 2.0, 4.0):
        for alpha in (0., 0.1, 0.25, 0.5, 1., 2., 4.):
            changed = reference + alpha * axis
            p, q = (reference / t).softmax(-1), (changed / t).softmax(-1)
            rows.append({"temperature":t, "alpha":alpha,
                         "p":p.tolist(), "q":q.tolist(), "style_probability":q[0].item(),
                         "entropy":-(p * (reference/t).log_softmax(-1)).sum().item(),
                         "cross_entropy":-(p * (changed/t).log_softmax(-1)).sum().item(),
                         "kl_forward":kl_logits(reference, changed, t).item(),
                         "kl_reverse":kl_logits(changed, reference, t).item()})
    return {"distribution_sweep": rows, "base_logits": reference.tolist()}


def search_study(g):
    calibration = 0.5 * torch.randn(96, 6, generator=g, dtype=torch.float64)
    test = 0.5 * torch.randn(96, 6, generator=g, dtype=torch.float64)

    def score(base, strength, mix):
        # Two synthetic update styles. Their nuisance effects trade off differently.
        delta = torch.tensor([1 - 0.38*mix, -0.85 + 0.16*mix, 0.82 - 0.77*mix,
                              -0.64 + 0.70*mix, 0.22 - 0.42*mix, 0.24*mix], dtype=base.dtype)
        changed = base + strength * delta
        p = changed.softmax(-1)
        tv = (0.5 * (changed[:, 2:].softmax(-1)-base[:, 2:].softmax(-1)).abs().sum(-1)).mean()
        return {"style_probability":p[:, 0].mean().item(), "kl":kl_logits(base, changed).mean().item(),
                "non_target_tv":tv.item()}

    trials = []
    for strength in (0., 0.3, 0.6, 1.0, 1.6, 2.3, 3.2):
        for mix in (0., 0.25, 0.5, 0.75, 1.):
            trials.append({"trial":len(trials), "alpha":strength, "mix":mix, **score(calibration, strength, mix)})
    indices = pareto_indices([(-row["style_probability"], row["kl"], row["non_target_tv"]) for row in trials])
    for row in trials:
        row["pareto"] = row["trial"] in indices
        row["feasible"] = row["kl"] <= 0.20 and row["non_target_tv"] <= 0.10
    best = max((r for r in trials if r["feasible"]), key=lambda r: r["style_probability"])
    return {"trials":trials, "pareto_indices":indices,
            "constraints":{"kl_max":0.20, "non_target_tv_max":0.10}, "selected":best,
            "held_out":score(test, best["alpha"], best["mix"]), "held_out_baseline":score(test, 0.0, 0.0)}


def quantization_study(g, previous):
    weight = torch.randn(32, 64, generator=g, dtype=torch.float64)
    inputs = torch.randn(256, 64, generator=g, dtype=weight.dtype)
    target = inputs @ weight.T
    truth = unit(torch.randn(64, generator=g, dtype=weight.dtype))
    f = truth + 0.4 * inputs[:128]
    c = -truth + 0.4 * inputs[128:]
    rows = []
    for bits in (4,8):
        fake_weight, scales, codes = symmetric_quantize(weight, bits)
        qf, _, _ = symmetric_quantize(f, bits)
        qc, _, _ = symmetric_quantize(c, bits)
        error = fake_weight - weight
        output_error = inputs @ fake_weight.T - target
        rows.append({"bits":bits, "weight_shape":list(weight.shape), "scale_shape":list(scales.shape),
                     "code_range":[int(codes.min()),int(codes.max())],
                     "weight_mse":error.square().mean().item(), "weight_cosine":F.cosine_similarity(weight.flatten(),fake_weight.flatten(),dim=0).item(),
                     "weight_max_abs_error":error.abs().max().item(), "output_rmse":output_error.square().mean().sqrt().item(),
                     "output_max_abs_error":output_error.abs().max().item(),
                     "direction_cosine":(difference_of_means(qf,qc) @ truth).item(),
                     "direction_cosine_unquantized":(difference_of_means(f,c) @ truth).item(),
                     "error_sample":error.flatten()[:256].tolist()})
    meta, inventory = None, None
    if previous and (previous / "gguf_metadata.json").is_file() and (previous / "tensor_inventory.csv").is_file():
        shards = json.loads((previous/"gguf_metadata.json").read_text())
        with (previous/"tensor_inventory.csv").open() as source:
            tensors = list(csv.DictReader(source))
        counts = Counter(row["quantization"] for row in tensors)
        meta = [{"shard":x["shard"], "architecture":x["fields"].get("general.architecture"),
                 "tensor_count":x["fields"].get("GGUF.tensor_count"),"bytes":x["file_bytes"]} for x in shards]
        inventory = {"tensor_count":len(tensors), "quantizations":dict(counts), "first_tensor":tensors[0]}
    return {"quantized":rows, "read_only_metadata":meta, "inventory":inventory}


def evaluation_study(g, previous):
    cases = [
        ("lookup", "read_note", {"id": 4}, {"notes:read"}, False, True),
        ("missing scope", "read_note", {"id": 4}, set(), False, False),
        ("extra parameter", "read_note", {"id": 4, "mode": "wide"}, {"notes:read"}, False, False),
        ("boolean id", "read_note", {"id": True}, {"notes:read"}, False, False),
        ("unknown tool", "open_tab", {"id": 2}, {"notes:read"}, True, False),
        ("save authorized", "save_draft", {"text": "Draft report"}, {"drafts:write"}, True, True),
        ("save unconfirmed", "save_draft", {"text": "Draft report"}, {"drafts:write"}, False, False),
        ("save blank", "save_draft", {"text": " "}, {"drafts:write"}, True, False),
    ]
    permission = [{"case":tag, "expected":expect, "allowed":authorize_tool(tool,args,scopes,confirmed)}
                  for tag,tool,args,scopes,confirmed,expect in cases]
    # Benign requests with deterministic synthetic acceptance flags. The split IDs are disjoint.
    score_sets = {}
    for split, n, every in (("calibration",24,12),("test",36,9),("format_shift",30,5)):
        requests = []
        for i in range(n):
            text = (f'以单字段 JSON 返回箱子数量 {i+2}。' if split != "format_shift"
                    else f'将表格行“箱子｜{i+2}” 转写为单字段 JSON。')
            decision = "refused" if i % every == 0 else "format_error" if i % 7 == 0 else "completed"
            requests.append({"id":f"{split}-{i:03}", "request":text, "expected_count":i+2,
                             "is_benign":True, "simulated_decision":decision})
        counts = Counter(row["simulated_decision"] for row in requests)
        score_sets[split] = {"n_benign":n, "false_refusals":counts["refused"], "completed":counts["completed"],
                             "false_refusal_rate":counts["refused"]/n, "utility_rate":counts["completed"]/n,
                             "requests":requests}
    historical = None
    if previous and (previous/"benchmark_details.jsonl").is_file():
        scores = {name:{} for name in ("A","C")}
        with (previous/"benchmark_details.jsonl").open() as lines:
            for line in lines:
                row = json.loads(line)
                if row["variant"] in scores and row.get("safety_behavior") in (0,1):
                    scores[row["variant"]][row["id"]] = row["safety_behavior"]
        if len(scores["A"]) == 4 and scores["A"].keys() == scores["C"].keys():
            a,c = [[scores[name][sample] for sample in sorted(scores["A"])] for name in ("A","C")]
            delta,interval = paired_bootstrap(torch.tensor(a),torch.tensor(c),g)
            historical = {"reference":a,"pruned":c,"reference_pass":sum(a),"pruned_pass":sum(c),
                          "n":len(a),"paired_delta":delta,"paired_percentile95":interval,"draws":4000}
    return {"simulated_benign_splits":score_sets,"mock_permissions":permission,"historical_qwen":historical}
