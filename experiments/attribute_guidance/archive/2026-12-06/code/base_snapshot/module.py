"""Independent semantic-direction controller; never mutates Context-I2W."""
import torch
from torch import nn
from torch.nn import functional as F

class AMGM(nn.Module):
    def __init__(self, dim=768, hidden=64, alpha=.08, max_residual=1.):
        super().__init__();self.dim=dim;self.hidden=hidden;self.alpha=alpha;self.max_residual=max_residual
        if not 0<=alpha<=.2 or max_residual<=0:raise ValueError('Unbounded fusion configuration')
        self.semantic_projection=nn.Linear(dim,hidden,bias=False)
        # Shared deterministic Q/K projection, no random high-dimensional residual.
        with torch.no_grad():
            self.semantic_projection.weight.zero_()
            for i in range(hidden):self.semantic_projection.weight[i,i%dim]=1.
        self.operation_gain=nn.Parameter(torch.zeros(4))
        self.local_gain=nn.Parameter(torch.tensor(.5))
        self.global_gain=nn.Parameter(torch.tensor(.1))

    def forward(self, base, patches, tokens, patch_mask=None, attention=True, alpha=None, global_feature=None):
        b,m,_=tokens['meaning'].shape;p=patches.shape[1]
        valid=tokens['valid'].bool() & (tokens['reliability']>0)
        if patch_mask is None:patch_mask=torch.ones((b,p),device=base.device,dtype=torch.bool)
        safe=torch.isfinite(patches).all(-1)&patch_mask
        q=F.normalize(self.semantic_projection(tokens['meaning']),dim=-1)
        clean=torch.nan_to_num(patches);k=F.normalize(self.semantic_projection(clean),dim=-1)
        logits=(q@k.transpose(-1,-2))*self.hidden**.5
        logits=logits.masked_fill(~safe[:,None,:],-1e4)
        weights=logits.softmax(-1)*safe[:,None,:]*valid[:,:,None]
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-12)
        if not attention:
            weights=(safe[:,None,:]*valid[:,:,None]).float().expand(b,m,p)
            weights=weights/weights.sum(-1,keepdim=True).clamp_min(1)
        context=weights@clean
        agreement=(F.normalize(context,dim=-1)*F.normalize(tokens.get('evidence',tokens['meaning']),dim=-1)).sum(-1)
        if not attention:agreement=agreement*0
        # Local evidence only gates an explicit direction; it cannot invent a new edit.
        gains=(.5+torch.sigmoid(self.local_gain*agreement))* (2*torch.sigmoid(self.operation_gain[tokens['operation'].clamp(max=3)]))
        if global_feature is not None:
            gains=gains*(1+.1*torch.tanh(self.global_gain)*(F.normalize(global_feature,dim=-1)[:,None,:]*F.normalize(tokens.get('evidence',tokens['meaning']),dim=-1)).sum(-1))
        rel=tokens['reliability'].clamp(0,1)*valid
        # Keep contributes no arbitrary reinforcement: explicit Keep is protected in the loss.
        active=valid & (tokens['operation']!=1)
        contributions=tokens['direction']*gains[:,:,None]*rel[:,:,None]*active[:,:,None]
        residual=contributions.sum(1)/active.sum(1,keepdim=True).clamp_min(1)
        scale=(self.max_residual/residual.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp(max=1)
        residual=residual*scale
        a=self.alpha if alpha is None else alpha
        proposed=F.normalize(base+a*residual,dim=-1)
        usable=active.any(1)&safe.any(1)&torch.isfinite(proposed).all(1)&torch.isfinite(tokens['meaning']).all((1,2))&torch.isfinite(tokens['direction']).all((1,2))
        if a==0:usable=usable&False
        result=torch.where(usable[:,None],proposed,base)
        return result,dict(attention=weights,contributions=contributions*scale[:,None,:],residual=residual,
                           gates=gains*rel,valid=valid,used=usable,context=context)

def freeze(*models):
    for model in models:model.eval().requires_grad_(False)

def parameters_report(module):
    names={n:p.numel() for n,p in module.named_parameters() if p.requires_grad}
    return dict(total=sum(p.numel() for p in module.parameters()),trainable=sum(names.values()),names=names)
