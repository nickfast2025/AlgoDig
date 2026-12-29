"""Optional PyTorch diagnostic: keep frequency bins together when shuffling time.

Input must be [batch, channels, frequency, time]. Check the encoder's axis
convention before applying this code. No PyTorch dependency for Fisher Words.
"""
import torch


def permute_time(x, *, shared=False, generator=None):
    """Return shuffled features and the permutation for each batch element."""
    if x.ndim != 4 or min(x.shape) < 1:
        raise ValueError("Expected nonempty [N, C, F, T]")
    n, c, f, t = x.shape
    count = 1 if shared else n
    order = torch.stack([torch.randperm(t, generator=generator, device=x.device)
                         for _ in range(count)]).expand(n, t)
    return x.gather(-1, order[:, None, None, :].expand(n, c, f, t)), order


if __name__ == "__main__":
    for n, c, f, t in [(5, 128, 8, 8), (3, 12, 5, 7)]:
        x = torch.arange(n*c*f*t).reshape(n, c, f, t)
        for shared in (False, True):
            y, p = permute_time(x, shared=shared, generator=torch.Generator().manual_seed(17))
            for i in range(n):
                torch.testing.assert_close(y[i], x[i].index_select(-1, p[i]))
            assert torch.equal(p[0], p[1]) == shared
            inv = p.argsort(-1)[:, None, None, :].expand_as(x)
            torch.testing.assert_close(y.gather(-1, inv), x)
            torch.testing.assert_close(y.sum(-1), x.sum(-1))
    print("Time-only checks passed on square and rectangular feature maps.")
