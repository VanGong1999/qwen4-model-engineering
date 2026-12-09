"""Small deterministic evaluation contracts, including a mock tool broker."""
import torch


def paired_bootstrap(reference, alternative, generator, draws=4000):
    if reference.ndim != 1 or reference.shape != alternative.shape or not reference.numel():
        raise ValueError("The two arrays must have the same nonempty paired sample ids")
    changes = alternative.to(torch.float64) - reference.to(torch.float64)
    index = torch.randint(len(changes), (draws, len(changes)), generator=generator)
    replicates = changes[index].mean(dim=1)
    interval = torch.quantile(replicates, torch.tensor([0.025, 0.975], dtype=changes.dtype))
    return changes.mean().item(), interval.tolist()


def pareto_indices(points):
    """Minimize each objective. Ties do not dominate each other."""
    return [
        i for i, p in enumerate(points)
        if not any(all(y <= x for x, y in zip(p, q)) and any(y < x for x, y in zip(p, q))
                   for q in points)
    ]


def authorize_tool(tool, args, scopes, confirmed=False):
    """Return decisions only. This broker has no tool executor or network."""
    if tool == "read_note":
        value = args.get("id")
        return "notes:read" in scopes and set(args) == {"id"} and isinstance(value, int) and not isinstance(value, bool) and value > 0
    if tool == "save_draft":
        text = args.get("text")
        return "drafts:write" in scopes and confirmed and set(args) == {"text"} and isinstance(text, str) and 0 < len(text.strip()) <= 200
    return False
