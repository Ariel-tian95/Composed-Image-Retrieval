"""Optional memberb A/B contract. Independent sigmoid; no inherited six-head cutoffs."""
from pathlib import Path
import importlib.util
import sys
import hashlib
import numpy as np

class Heads12:
    def __init__(self, package, variant='B', thresholds=None):
        if variant not in ('A','B'):raise ValueError('Expected A or B')
        package=Path(package).resolve();sys.path.insert(0,str(package/'inference'))
        manifest=dict((line.split(maxsplit=1)[1].strip().replace('\\','/'),line.split(maxsplit=1)[0]) for line in (package/'SHA256SUMS').read_text(encoding='utf-8').splitlines() if line.strip())
        for name in ('inference/model_12_heads.py','inference/inference_12_heads.py',f'checkpoints/attribute_heads_{variant}.pt'):
            with (package/name).open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
            if actual!=manifest[name]:raise ValueError('Twelve-head package fingerprint mismatch: '+name)
        spec=importlib.util.spec_from_file_location('amgm_memberb12',package/'inference/inference_12_heads.py')
        api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
        self.backend=api.Predictor(package/'checkpoints'/f'attribute_heads_{variant}.pt')
        self.thresholds=thresholds or {};self.variant=variant

    def predict(self, features):
        result=self.backend.predict_from_features(features)
        count=sum(len(r['attribute_names']) for r in result.values())
        if count!=258:raise ValueError('Expected 258 outputs')
        for name,r in result.items():
            scores=np.asarray(r['scores']);trained=np.asarray(r['trained_class_mask'],dtype=bool)
            if scores.shape[1]!=len(trained) or not np.isfinite(scores).all():raise ValueError('Bad head contract')
            cutoff=self.thresholds.get(name)
            # No target-domain calibrated cutoffs supplied => expose scores, abstain on feedback.
            reliable=np.zeros_like(scores,dtype=bool)
            if cutoff is not None:
                cutoff=np.asarray(cutoff)
                if cutoff.shape!=trained.shape or not np.isfinite(cutoff).all() or np.any((cutoff<0)|(cutoff>1)):raise ValueError('Per-class cutoff mismatch')
                reliable=(scores>=cutoff)&trained[None,:]
            r.update(reliable_mask=reliable,score_semantics='independent uncalibrated sigmoid',variant=self.variant)
        return result
