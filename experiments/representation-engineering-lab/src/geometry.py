"""Linear algebra for synthetic data and independent toy linear layers."""
import torch
from torch.nn import functional as F


def unit(vector):
    norm = vector.norm(dim=-1, keepdim=True)
    if (norm == 0).any():
        raise ValueError("A zero vector has no direction")
    return vector / norm


def difference_of_means(formal, casual):
    return unit(formal.mean(dim=-2) - casual.mean(dim=-2))


def pca(centered_observations):
    """Center rows and return right singular vectors and sample variances."""
    if centered_observations.shape[0] < 2:
        raise ValueError("PCA requires at least two observations")
    centered = centered_observations - centered_observations.mean(dim=0)
    _, singular_values, axes = torch.linalg.svd(centered, full_matrices=False)
    return axes, singular_values.square() / (len(centered) - 1)


def project(vector, direction):
    direction = unit(direction)
    parallel = (vector * direction).sum(dim=-1, keepdim=True) * direction
    return parallel, vector - parallel


def orthogonal_projector(direction):
    direction = unit(direction)
    return torch.eye(len(direction), device=direction.device, dtype=direction.dtype) - torch.outer(direction, direction)


def kl_logits(reference, changed, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    log_p = F.log_softmax(reference / temperature, dim=-1)
    log_q = F.log_softmax(changed / temperature, dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


def symmetric_quantize(weight, bits, block_size=32):
    """Simulate symmetric uniform blocks in floating point, without GGUF packing."""
    if bits not in (4, 8) or block_size < 1 or weight.shape[-1] % block_size:
        raise ValueError("Use 4 or 8 bits and blocks that divide the last dimension")
    blocks = weight.reshape(-1, block_size)
    max_int = 2 ** (bits - 1) - 1
    scales = blocks.abs().amax(dim=-1, keepdim=True) / max_int
    denominator = torch.where(scales > 0, scales, torch.ones_like(scales))
    codes = (blocks / denominator).round().clamp(-max_int, max_int).to(torch.int8)
    return (codes * scales).reshape_as(weight), scales, codes
