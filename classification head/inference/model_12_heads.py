"""Inference architecture requires only PyTorch, no Parquet or training data."""
import torch
from torch import nn
class AttributeHeads(nn.Module):
 def __init__(self,schema):
  super().__init__();self.schema=schema
  self.heads=nn.ModuleDict({d:nn.Sequential(nn.Linear(768,256),nn.ReLU(),nn.Dropout(.2),nn.Linear(256,len(schema['head_indices'][d]))) for d in schema['dimensions']})
 def forward(self,x):
  out=x.new_zeros((len(x),258))
  for d,js in self.schema['head_indices'].items():out[:,js]=self.heads[d](x)
  return out
