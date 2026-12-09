from itertools import product
import json
import os
from pathlib import Path

import pytest
import torch

from src.evaluation import authorize_tool, paired_bootstrap, pareto_indices
from src.geometry import difference_of_means, kl_logits, orthogonal_projector, pca, project, symmetric_quantize, unit
from src.model import ActivationCapture, ModelConfig, TinyTransformer


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_causal_decode_matches_prefix(device):
    m = TinyTransformer(ModelConfig()).to(device).eval()
    tokens = torch.arange(12, device=device).reshape(2, 6)
    with torch.inference_mode():
        result = m(tokens)
        expected = m(tokens[:, :4])
    assert result.shape == (2, 6, 128)
    torch.testing.assert_close(result[:, :4], expected, atol=2e-6, rtol=1e-5)


def test_hook_alignment_and_cleanup_on_exception():
    m = TinyTransformer(ModelConfig()).eval()
    points = m.observation_points()
    tokens = torch.ones((2, 4), dtype=torch.long)
    with ActivationCapture(points) as full:
        m(tokens)
    with pytest.raises(RuntimeError, match="intentional"):
        with ActivationCapture(points, -1) as token:
            m(tokens)
            raise RuntimeError("intentional")
    assert len(full.records) == 24
    for name, record in full.records.items():
        torch.testing.assert_close(record["value"][:, -1], token.records[name]["value"])
    assert not any(p._forward_hooks for p in points.values())
    assert not token.handles


def test_projection_distance_pythagoras_and_rank():
    x = torch.tensor([3., 4.], dtype=torch.float64)
    d = torch.tensor([1., 1.], dtype=x.dtype)
    parallel, perpendicular = project(x, d)
    p = orthogonal_projector(d)
    torch.testing.assert_close(p @ x, perpendicular)
    torch.testing.assert_close(p @ p, p)
    torch.testing.assert_close(p.T, p)
    assert abs(perpendicular @ d) < 1e-12
    assert x.square().sum() == pytest.approx((parallel.square().sum() + perpendicular.square().sum()).item())
    assert int(torch.linalg.matrix_rank(p)) == 1
    with pytest.raises(ValueError):
        unit(torch.zeros(2))


def test_direction_and_pca_with_known_axis():
    f = torch.tensor([[2., 0.], [3., 0.], [1., 0.]], dtype=torch.float64)
    c = -f
    torch.testing.assert_close(difference_of_means(f, c), torch.tensor([1., 0.], dtype=f.dtype))
    axes, variances = pca(torch.cat([f, c]))
    assert abs(axes[0,0]) == pytest.approx(1)
    assert variances[1] == 0


def test_runtime_intervention_changes_outputs_only_inside_scope():
    m = TinyTransformer(ModelConfig()).eval()
    x = torch.ones((1, 5), dtype=torch.long)
    with torch.inference_mode():
        y = m(x)
        handle = m.blocks[0].resid_post.register_forward_hook(
            lambda _module,_args,output:output+torch.arange(64,dtype=output.dtype)/16
        )
        try:
            changed=m(x)
        finally:
            handle.remove()
        restored=m(x)
    assert not torch.allclose(y,changed)
    torch.testing.assert_close(y,restored,atol=0,rtol=0)


def test_weight_left_and_right_with_bias():
    g=torch.Generator().manual_seed(64)
    w=torch.randn(12,8,generator=g,dtype=torch.float64)
    b=torch.randn(12,generator=g,dtype=torch.float64)
    x=torch.randn(7,8,generator=g,dtype=torch.float64)
    u=unit(torch.randn(12,generator=g,dtype=torch.float64))
    v=unit(torch.randn(8,generator=g,dtype=torch.float64))
    p,q=orthogonal_projector(u),orthogonal_projector(v)
    torch.testing.assert_close(x@(p@w).T+p@b,(x@w.T+b)@p,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close(x@(w@q).T+b,(x@q)@w.T+b,atol=1e-12,rtol=1e-12)
    torch.testing.assert_close((w@q)@v,torch.zeros(12,dtype=w.dtype),atol=1e-12,rtol=0)


def test_kl_identity_direction_temperature_and_stability():
    x=torch.tensor([1000.,999.,998.],dtype=torch.float64)
    y=x+torch.tensor([1.,-1.,1.])
    assert kl_logits(x,x).item()==pytest.approx(0,abs=1e-15)
    assert kl_logits(x,y)>0
    assert abs(kl_logits(x,y)-kl_logits(y,x))>0.01
    assert kl_logits(x,y,2)<kl_logits(x,y,1)
    with pytest.raises(ValueError):
        kl_logits(x,y,0)


def test_quantization_codes_zero_block_and_relative_error():
    g=torch.Generator().manual_seed(123)
    w=torch.randn(10,64,generator=g)
    w[0,:32]=0
    q4,scales,codes=symmetric_quantize(w,4)
    q8,_,_=symmetric_quantize(w,8)
    assert scales.shape==(20,1)
    assert codes.dtype==torch.int8 and codes.min()>=-7 and codes.max()<=7
    assert torch.equal(q4[0,:32],w[0,:32])
    assert (q4-w).square().mean() > (q8-w).square().mean()


def test_pareto_orientation_and_duplicate_points():
    points=[(0,2,1),(1,1,0),(2,2,2),(1,1,0),(1,3,3)]
    assert pareto_indices(points)==[0,1,3]


def test_tool_permission_and_pair_bootstrap():
    assert authorize_tool("save_draft",{"text":"test"},{"drafts:write"},True)
    assert not authorize_tool("save_draft",{"text":"test"},{"drafts:write"},False)
    assert not authorize_tool("read_note",{"id":True},{"notes:read"})
    assert not authorize_tool("read_note",{"id":1,"other":0},{"notes:read"})
    delta,interval=paired_bootstrap(torch.ones(4),torch.tensor([1.,1.,0.,0.]),torch.Generator().manual_seed(7))
    assert delta==-.5 and interval==[-1.,0.]
    with pytest.raises(ValueError):
        paired_bootstrap(torch.ones(4),torch.zeros(3),torch.Generator())


def test_checked_results_cover_exact_sweeps_and_history():
    root=Path(os.environ.get("LAB_TEST_METRICS", Path(__file__).resolve().parents[1]/"outputs/metrics"))
    if not (root/"run.json").is_file():
        pytest.skip("Run experiments to check report artifacts")
    load=lambda name:json.loads((root/f"{name}.json").read_text())
    assert set(load("run")["completed"])=={f"{i:02}" for i in range(1,11)}
    assert {(row["samples_per_group"],row["noise"]) for row in load("03")["grid"]}==set(product((8,32,128,512),(.25,.75,1.5,3.)))
    assert load("05")["baseline_restored"]
    assert load("08")["selected"]["feasible"]
    assert all(r["expected"]==r["allowed"] for r in load("10")["mock_permissions"])
    history=load("10")["historical_qwen"]
    if history is not None:
        assert (history["reference_pass"],history["pruned_pass"],history["n"])==(4,2,4)
