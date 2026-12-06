"""Controlled named axes and artificial local tokens; NOT FashionIQ evidence."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from module import AMGM, parameters_report
from optimize import adapt

def fixture(dim=16):
    torch.manual_seed(20261206)
    axes=torch.eye(dim)
    # sleeve short=e0,long=e1, stripes=e2, red=e3; object=e4.
    base=F.normalize((axes[1]+axes[2]+axes[3]+axes[4]).unsqueeze(0),dim=-1)
    meaning=torch.stack([axes[1],axes[2],axes[3]]).unsqueeze(0)
    direction=torch.stack([axes[0]-axes[1],-axes[2],axes[3]]).unsqueeze(0)
    tokens=dict(meaning=meaning,evidence=meaning.clone(),direction=direction,valid=torch.ones(1,3,dtype=torch.bool),
                operation=torch.tensor([[0,3,1]]),reliability=torch.ones(1,3))
    patches=torch.stack([axes[1],axes[2],axes[3],axes[4]]).unsqueeze(0)
    return base,patches,tokens

def experiment():
    base,patches,tokens=fixture();module=AMGM(16,16,alpha=.08)
    q,info=module(base,patches,tokens)
    rows={}
    for label,pm in [('delete_high',torch.tensor([[False,True,True,True]])),('delete_low',torch.tensor([[True,True,True,False]]))]:
        other,_=module(base,patches,tokens,patch_mask=pm);rows[label]=float((other-q).norm())
    swapped={k:v.clone() for k,v in tokens.items()};swapped['direction'][:,0]*=-1
    reverse,_=module(base,patches,swapped)
    disabled={k:v.clone() for k,v in tokens.items()};disabled['valid'][:,0]=False
    drop,_=module(base,patches,disabled)
    keep={k:v.clone() for k,v in tokens.items()};keep['operation'][:,0]=1
    kept,_=module(base,patches,keep)
    shuffled={k:v.clone() for k,v in tokens.items()};shuffled['meaning']=shuffled['meaning'][:,[2,0,1]]
    wrong,_=module(base,patches,shuffled)
    permuted,_=module(base,patches[:,[2,1,0,3]],tokens)
    gallery=F.normalize(torch.randn(12,16),dim=-1);feedback=torch.linspace(-1,1,12);reliability=torch.ones(12)
    updated,diag=adapt(module,base,patches,tokens,gallery,feedback,reliability)
    return dict(kind='synthetic_known_axes_only',seed=20261206,parameters=parameters_report(module),
                baseline=base[0].tolist(),fixed=q[0].tolist(),updated=updated[0].tolist(),
                short_gain=float(q[0,0]-base[0,0]),long_change=float(q[0,1]-base[0,1]),
                stripes_change=float(q[0,2]-base[0,2]),red_change=float(q[0,3]-base[0,3]),
                attention=info['attention'][0].detach().tolist(),interventions=dict(rows,
                reverse_short_delta=float(reverse[0,0]-base[0,0]),drop_operation_shift=float((drop-q).norm()),
                modify_to_keep_shift=float((kept-q).norm()),shuffled_meaning_shift=float((wrong-q).norm()),
                patch_permutation_shift=float((permuted-q).norm())),optimization=diag,
                interpretation='Permutation of patch order should be invariant. Meaning shuffling may be weak; no visual localization claim.')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path(__file__).parent/'results/synthetic.json');a=p.parse_args()
    r=experiment();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(r,indent=2),encoding='utf-8');print(json.dumps(r,indent=2))
