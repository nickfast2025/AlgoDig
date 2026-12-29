"""Reference implementation for one standardized word. PyTorch is unnecessary."""
import numpy as np


def pool(H):
    """H contains frame contributions, shape (28, 984)."""
    def block(a):
        v = a.mean(axis=0)
        v = np.sign(v) * np.sqrt(np.abs(v))
        return v / max(np.linalg.norm(v), 1e-8)

    whole = block(H)
    local = [block(H[i:i+12]) for i in (0, 8, 16)]
    regional = np.r_[np.sqrt(.6)*whole, np.sqrt(.4/3)*np.concatenate(local)]
    return whole, regional


def contributions(x, weights, centers, variances):
    """Unaveraged Fisher blocks in component-major order."""
    assert x.shape == (28, 20)
    assert centers.shape == variances.shape == (24,20)
    z = (x[:, None, :] - centers) / np.sqrt(variances)
    lp = np.log(weights) - 0.5 * (np.log(variances) + z*z).sum(-1)
    post = np.exp(lp - lp.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    a = (post / np.sqrt(weights))[:, :, None]
    zero = ((post - weights)/np.sqrt(weights))[:, :, None]
    return np.concatenate((zero, a*z, a*(z*z-1)/np.sqrt(2)), axis=-1).reshape(28,984)


if __name__ == "__main__":
    rng = np.random.default_rng(17)
    h = contributions(rng.normal(size=(28,20)), np.ones(24)/24,
                      rng.normal(size=(24,20)),np.ones((24,20)))
    w, r = pool(h)
    wr, rr = pool(h[::-1])
    assert w.shape == (984,) and r.shape == (3936,)
    assert np.allclose(w, wr) and not np.allclose(r, rr)
    assert np.allclose([np.linalg.norm(w),np.linalg.norm(r)],1)
    print('Passed. The whole block is invariant to reversal of fixed frame contributions.')
