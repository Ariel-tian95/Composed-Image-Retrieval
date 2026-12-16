"""Pure numerical method. No caption parser, labels, target IDs, or trained heads."""
import numpy as np

EPS = 1e-8


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n <= EPS):
        raise ValueError('nonfinite or zero vector')
    return x / n


def orth(x, tol=1e-6, cap=None):
    u, s, _ = np.linalg.svd(np.asarray(x, dtype=np.float64), full_matrices=False)
    if not len(s) or s[0] <= EPS:
        raise ValueError('empty semantic span')
    k = int(np.sum(s > max(EPS, s[0] * tol)))
    if cap is not None:
        k = min(k, cap)
    return u[:, :k].astype('f'), s.tolist()


def concept_basis(encoded, cap, tol):
    """encoded: [templates, states, dim]. Center within template, not across queries."""
    x = unit(encoded)
    if x.ndim != 3 or min(x.shape[:2]) < 2:
        raise ValueError('need >=2 templates and concepts')
    contrasts = (x - x.mean(axis=1, keepdims=True)).mean(axis=0)
    b, singular = orth(contrasts.T, tol, cap)
    return b, singular


def project(x, b):
    return (x @ b) @ b.T


def soft_direction(d, bases, uniform=False):
    """Nonexclusive soft gates: e_a^2 / sum(e_b^2); no hard filtering."""
    d = np.asarray(d, dtype='f')
    if d.ndim != 2 or not bases or not np.isfinite(d).all():
        raise ValueError('invalid direction input')
    components = [project(d, b) for b in bases]
    energy = np.stack([np.sum(p*p, axis=1) for p in components], axis=1)
    if uniform:
        weights = np.full_like(energy, 1 / len(bases))
    else:
        total = energy.sum(axis=1, keepdims=True)
        weights = np.divide(energy, total, out=np.zeros_like(energy), where=total > EPS**2)
    delta = sum(w[:, None]*p for w, p in zip(weights.T, components))
    return delta, weights


def match_norm(x, reference):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    ref = np.linalg.norm(reference, axis=1, keepdims=True)
    # A control with no direction cannot be made nonzero; record/raise if relevant.
    if np.any((n <= EPS) & (ref > EPS)):
        raise ValueError('nonzero semantic update but zero control direction')
    return x * np.divide(ref, n, out=np.zeros_like(ref), where=n > EPS)


def random_bases(bases, seed):
    """Random isometry of the union span; preserves each rank and mutual overlaps."""
    u, _ = orth(np.concatenate(bases, axis=1))
    z, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=u.shape))
    return [(z @ (u.T @ b)).astype('f') for b in bases]


def edit_visual(v, delta, strength):
    if v.shape != delta.shape:
        raise ValueError('shape mismatch')
    if strength == 0:
        return v.copy()
    return unit(v + strength * delta)


def query_edit(v, t, q, delta, strength, route):
    """Actually edit v, then carry visual displacement into q0 (B), or compose (A)."""
    if strength == 0:
        return q.copy() if route == 'B' else unit(v+t)
    changed = edit_visual(v, delta, strength)
    if route == 'A':
        return unit(changed + t)
    if route == 'B':
        return unit(q + (changed-v))
    raise ValueError('unknown route')


def slerp(v, t, a):
    v, t = unit(v), unit(t)
    dot = np.clip((v*t).sum(1, keepdims=True), -1, 1)
    theta = np.arccos(dot)
    sin = np.sin(theta)
    if np.any(dot < -1+1e-6):
        raise ValueError('antipodal slerp ambiguity')
    safe = np.maximum(sin, 1e-7)
    result = np.sin((1-a)*theta)/safe*v + np.sin(a*theta)/safe*t
    return unit(np.where(dot > 1-1e-6, (1-a)*v+a*t, result))


def ranks(query, gallery, targets, batch=128, device='cpu'):
    """Exact full-gallery cosine, same tie/reference policy as upstream."""
    targets = np.asarray(targets)
    if len(query) != len(targets) or not np.issubdtype(targets.dtype, np.integer) or np.any(targets<0) or np.any(targets>=len(gallery)):
        raise ValueError('invalid target index')
    if not np.isfinite(query).all() or not np.isfinite(gallery).all():
        raise ValueError('nonfinite feature')
    if device == 'cuda':
        import torch
        g = torch.as_tensor(gallery, device='cuda')
    result = []
    for i in range(0,len(query),batch):
        x = query[i:i+batch]
        if device == 'cuda':
            import torch
            score = (torch.as_tensor(x,device='cuda') @ g.T).cpu().numpy()
        else:
            score = x @ gallery.T
        y = targets[i:i+len(x)]
        target = score[np.arange(len(x)),y,None]
        result.extend(1+(score>target).sum(1)+((score==target)&(np.arange(len(gallery))<y[:,None])).sum(1))
    return np.asarray(result,dtype=np.int64)
