"""CPU development interface; no training and no production integration."""
import torch,numpy as np

def head_guided_basis(predictor,reference_feature,attribute_ids):
 keys=predictor.schema['keys']; positions=[keys.index(k) for k in attribute_ids]
 if not positions or any(not predictor.trained[i] for i in positions): raise ValueError('Explicit trained attributes required')
 if len(positions)>16: raise ValueError('Development rank limit exceeded')
 predictor.model.eval().requires_grad_(False)
 x=torch.as_tensor(reference_feature,dtype=torch.float32).reshape(1,768).clone().requires_grad_(True)
 y=predictor.model(torch.nn.functional.normalize(x,dim=1)); directions=[]
 for i in positions:
  g=torch.autograd.grad(y[0,i],x,retain_graph=True)[0].detach().numpy().reshape(768)
  if np.linalg.norm(g)>1e-8: directions.append(g)
 if not directions: raise ValueError('Empty gradient basis')
 u,s,_=np.linalg.svd(np.stack(directions,axis=1).astype(np.float64),full_matrices=False)
 return u[:,s>max(s[0]*1e-8,1e-10)].astype(np.float32)

def score_development(base_scores,modification_features,gallery_features,bases,query_weights,alpha=1.5):
 b=np.asarray(base_scores,np.float32); m=np.asarray(modification_features,np.float32); g=np.asarray(gallery_features,np.float32); w=np.asarray(query_weights,np.float32)
 if len(m)>32 or b.shape!=(len(m),len(g)) or len(bases)!=len(m) or w.shape!=(len(m),): raise ValueError('At most 32 development queries')
 if not np.isfinite(w).all() or np.any((w<0)|(w>1)): raise ValueError('Invalid explicit weights')
 def unit(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)
 out=np.empty_like(b)
 for i,U in enumerate(bases):
  q=unit(m[i:i+1]+(alpha-1)*(m[i:i+1]@U)@U.T); gg=unit(g+(alpha-1)*(g@U)@U.T)
  out[i]=(1-w[i])*b[i]+w[i]*(q@gg.T)[0]
 return out
