"""Bridge the unmodified B delivery to verified Context-I2W image features.

The training encoder's historical equivalence and FashionIQ accuracy remain
unverified. This module verifies compatibility with B's delivered candidate.
"""
import importlib.util
from pathlib import Path

import numpy as np
import torch

from common import ROOT
from feature_cache import digest, stable_transform_repr, validate


def load_api(package=None, device='cpu'):
    package = Path(package or ROOT / 'attribute_recognition').resolve()
    spec = importlib.util.spec_from_file_location('_pilot_memberb_predict', package / 'predict.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    # Bind only this module instance; do not alter process-wide environment/config.
    api._device = lambda: torch.device(device)
    return api


class MemberB:
    def __init__(self, checkpoint, transform, device='cpu', package=None):
        self.api = load_api(package, device)
        self.package = Path(self.api.__file__).parent
        self.api._verify_encoder_source(ROOT)
        self.api._check_digest(Path(checkpoint), self.api.CHECKPOINT_SHA256)
        from model.clip import _transform
        expected = _transform(224, is_train=False)
        if stable_transform_repr(transform) != stable_transform_repr(expected):
            raise ValueError('Member B preprocessing differs from verified encoder')
        self.api.initialize(include_encoder=False)
        self.provenance = dict(
            backend='memberb', checkpoint=digest(checkpoint),
            transform=stable_transform_repr(transform),
            encoder_sources={p: digest(ROOT / p) for p in self.api.SOURCE_HASHES},
            package_sources={p.name: digest(p) for p in sorted(self.package.glob('*.py'))},
            vocabulary=digest(self.package / 'vocabulary.json'),
            thresholds=digest(self.package / 'thresholds.json'),
            frozen_heads=digest(self.package / 'frozen_heads.json'),
            head_files={a: digest(self.package / r['file']) for a, r in
                        self.api._json('frozen_heads.json')['models'].items()},
            training_encoder_equivalence='unverified', fashioniq_accuracy='unverified')

    def predict_features(self, features):
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError('Expected a float32 [N,768] tensor')
        # Uses the exact B public API and frozen softmax/sigmoid/threshold rules.
        return [self.api.predict_from_features(row) for row in features.cpu().numpy()]


def sleeve_distribution(prediction):
    p = prediction['sleeve_length']['probabilities']
    return np.array([p['Sleeveless'], p['Short Sleeves'], 0., p['Long Sleeved']], dtype=np.float32)


def sleeve_supported(constraint):
    values = [constraint['requested_value'], *constraint['exclude_values'].split('|')]
    return 'three_quarter' not in values


def constraint_feedback(constraint, reference, candidate, confidence=.35, margin=.06):
    """Native B labels only. Multi-label outputs are independent sigmoid scores.

    Rejected/unknown evidence contributes zero; a missing multi-label output is
    never treated as confirmed absence. Exclusions require a positive prediction
    of the excluded label, so absence alone cannot create positive feedback.
    """
    attr = constraint['attribute']
    if attr not in candidate or constraint.get('parse_status', 'parsed') != 'parsed':
        return 0., 'unsupported', None
    ref, cand = reference[attr], candidate[attr]
    operation = constraint['operation']
    requested = constraint.get('requested_value', '')
    excluded = [v for v in constraint.get('exclude_values', '').split('|') if v]
    probs = cand['probabilities']
    labels = excluded if operation == 'exclude' else ([requested] if requested else [])
    if len(excluded) != len(set(excluded)):
        return 0., 'unsupported', None
    if any(v not in probs for v in labels):
        return 0., 'unsupported', None
    multi = isinstance(cand['value'], list)
    def enough(record):
        if record['status'] != 'predicted':
            return False
        if isinstance(record['value'], list):
            return bool(record['value'])  # B's frozen per-class thresholds already applied.
        scores = sorted(record['probabilities'].values())
        return scores[-1] >= confidence and scores[-1] - scores[-2] >= margin
    if not enough(cand):
        return 0., 'insufficient', None
    if operation == 'preserve' and not requested:
        if not enough(ref):
            return 0., 'insufficient', None
        if multi:
            labels = ref['value']
            if not all(v in cand['value'] for v in labels):
                return 0., 'insufficient', None
            p = float(np.mean([probs[v] for v in labels]))
        else:
            p = sum(v * probs[k] for k, v in ref['probabilities'].items())
    elif operation == 'exclude' and excluded:
        if multi:
            if not all(v in cand['value'] for v in excluded):
                return 0., 'insufficient', None
            p = 1. - max(probs[v] for v in excluded)
        else:
            p = 1. - sum(probs[v] for v in excluded)
    elif operation in ('modify', 'preserve') and requested:
        if multi and requested not in cand['value']:
            return 0., 'insufficient', None
        p = probs[requested]
    else:
        return 0., 'no_constraint', None
    return float(np.clip(2*p-1, -1, 1)), 'satisfied' if p >= .5 else 'violation', float(p)


def read_verified_bundle(path, checkpoint, transform):
    bundle = torch.load(path, map_location='cpu', weights_only=True)
    metadata = bundle['metadata']
    expected = dict(metadata, checkpoint=digest(checkpoint),
                    source=digest(ROOT / 'model/model.py'),
                    transform=stable_transform_repr(transform),
                    encoder='Context-I2W encode_image float32 L2')
    features = validate(bundle, expected)
    if len(metadata['ids']) != len(set(metadata['ids'])) or len(metadata['images']) != len(features):
        raise ValueError('Invalid cached image identities')
    # Offline bundles have hashes but no pixels; caller must supply trusted cache.
    return metadata['ids'], features
