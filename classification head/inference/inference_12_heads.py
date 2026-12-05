"""Portable 12-head inference; B by default. No encoder or training data needed."""
from pathlib import Path
import numpy as np
import torch
from model_12_heads import AttributeHeads
ROOT=Path(__file__).resolve().parents[1]
class Predictor:
    def __init__(self,model_path=None):
        path=Path(model_path) if model_path is not None else ROOT/'checkpoints/attribute_heads_B.pt'
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        self.schema=checkpoint['schema'];self.trained=checkpoint['trained_class_mask']
        self.experiment=checkpoint['experiment']
        self.model=AttributeHeads(self.schema)
        self.model.load_state_dict(checkpoint['state_dict'],strict=True);self.model.eval()
    def predict_from_features(self,features):
        x=torch.as_tensor(features).detach().to(device='cpu',dtype=torch.float32)
        if x.ndim!=2 or x.shape[1]!=768 or not torch.isfinite(x).all():
            raise ValueError('Expected finite NumPy array or Torch tensor [N,768]')
        if (x.norm(dim=1)==0).any():raise ValueError('Zero feature vectors are not supported')
        x=torch.nn.functional.normalize(x,dim=1)
        with torch.inference_mode():
            scores=torch.cat([self.model(b).sigmoid() for b in x.split(512)]) if len(x) else torch.empty((0,258))
        return {d:{'attribute_names':[self.schema['attributes'][j]['value'] for j in js],
                   'attribute_ids':[self.schema['keys'][j] for j in js],
                   'scores':scores[:,js].numpy(),
                   'trained_class_mask':[self.trained[j] for j in js],
                   'scores_are_calibrated_probabilities':False}
                for d,js in self.schema['head_indices'].items()}
_default_predictor=None
def predict_from_features(features):
    global _default_predictor
    if _default_predictor is None:_default_predictor=Predictor()
    return _default_predictor.predict_from_features(features)
