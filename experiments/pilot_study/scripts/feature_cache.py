"""Validated content-addressed global image features; legacy tensors are not trusted."""
import hashlib
import json
from pathlib import Path
import torch

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def validate(bundle, metadata):
    if bundle['metadata'] != metadata:
        raise ValueError('Feature provenance mismatch')
    f = bundle['features']
    if f.dtype != torch.float32 or f.shape != (len(metadata['ids']), 768):
        raise ValueError('Feature shape/dtype mismatch')
    if not torch.isfinite(f).all() or not torch.allclose(f.norm(dim=-1), torch.ones(len(f)), atol=1e-4):
        raise ValueError('Invalid feature values or L2 norms')
    return f

@torch.inference_mode()
def image_cache(model, ids, paths, transform, device, batch_size, checkpoint, directory):
    from common import pil_load
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    meta = dict(checkpoint=digest(checkpoint), ids=list(ids),
                images=[digest(p) for p in paths], transform=repr(transform),
                encoder='Context-I2W encode_image float32 L2',
                source=digest(Path(__file__).resolve().parents[3] / 'model/model.py'))
    key = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    file = directory / ('images_' + key + '.pt')
    if file.exists():
        return validate(torch.load(file, weights_only=True, map_location='cpu'), meta), True
    # Reuse verified subsets, including full-gallery caches for candidate scoring.
    found = {}
    for old in sorted(directory.glob('images_*.pt')):
        b = torch.load(old, weights_only=True, map_location='cpu'); m = b['metadata']
        if any(m[k] != meta[k] for k in ('checkpoint', 'transform', 'encoder', 'source')):
            continue
        f = validate(b, m)
        for i, name in enumerate(m['ids']):
            found[(name, m['images'][i])] = f[i]
    result = [found.get((name, sha)) for name, sha in zip(ids, meta['images'])]
    missing = [i for i, f in enumerate(result) if f is None]
    for start in range(0, len(missing), batch_size):
        indexes = missing[start:start + batch_size]
        pixels = torch.stack([transform(pil_load(paths[i])) for i in indexes]).to(device)
        features = torch.nn.functional.normalize(model.encode_image(pixels).float(), dim=-1).cpu()
        for i, f in zip(indexes, features): result[i] = f
        print('Encoded missing images', min(start + batch_size, len(missing)), '/', len(missing), flush=True)
    bundle = dict(metadata=meta, features=torch.stack(result))
    validate(bundle, meta)
    temporary = file.with_suffix('.tmp'); torch.save(bundle, temporary); temporary.replace(file)
    return bundle['features'], not missing
