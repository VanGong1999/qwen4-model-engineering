import numpy as np

from score_experts import CHANNELS, WEIGHTS, score, selection


def test_weights_reap_and_dormant_mtp_are_distinct():
    groups = {}
    for domain in WEIGHTS:
        group = {name: np.full((40, 4), 1.0) for name in CHANNELS}
        if domain == "extraction":
            group["mass"][:, 0] = 3
            group["weighted_norm"][:, 2] = 9
        elif domain == "tool":
            group["mass"][:, 1] = 2
        groups[(domain, 0, "input")] = group
    mixed, specialized, domains = score(groups, "mass", 1)
    assert np.isclose(specialized[0, 0], .4 * .5 + .35 * .2 + .25 * .25)
    assert not np.isclose(mixed[0, 0], specialized[0, 0])
    assert all(np.isclose(result[0].sum(), 1) for result in domains.values())
    reap = score(groups, "reap", 1)[1]
    assert reap[0].argmax() == 2
    keep = selection(specialized, 4, 2, 2, "task", "mass", 1)
    assert [label["source"] for label in keep["layers"]["0"]] == [0, 1]
    assert [label["score"] for label in keep["layers"]["40"]] == [None, None]
