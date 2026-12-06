"""Protocol B: episodic AMGM-only AdamW. Teacher is detached; no target labels."""
import copy
import torch
import torch.nn.functional as F
import bootstrap
from adaptation import feedback_target

DEFAULTS=dict(steps=3,lr=1e-4,weight_decay=0.,grad_clip=.1,temperature=.07,
              feedback_strength=2.,min_candidates=5,operation_weight=.1,
              feedback_weight=1.,anchor_weight=10.,max_drift=.15)

def losses(q,base,features,target,tokens,cfg):
    feedback=F.kl_div(F.log_softmax((q@features.T).flatten()/cfg['temperature'],-1),target,reduction='sum')
    direction=F.normalize(tokens['direction'],dim=-1)
    progress=((q-base)[:,None,:]*direction).sum(-1)
    active=tokens['valid'] & (tokens['operation']!=1)
    # Each explicit operation has its own shortfall; another attribute cannot cancel it.
    per=F.relu(.01-progress)*tokens['reliability']*active
    operation=per.sum()/active.sum().clamp_min(1)
    anchor=(q-base).square().sum()
    keep=tokens['valid'] & (tokens['operation']==1)
    preserve=(((q-base)[:,None,:]*F.normalize(tokens['meaning'],dim=-1)).sum(-1).square()*keep).sum()
    return dict(feedback=feedback,operation=operation,preservation=anchor+preserve)

def adapt(module,base,patches,tokens,features,feedback,reliability,cfg=None,attention=True,global_feature=None):
    cfg=dict(DEFAULTS,**(cfg or {}));initial=copy.deepcopy(module.state_dict())
    base=base.detach();patches=patches.detach();features=features.detach()
    tokens={k:v.detach() for k,v in tokens.items()}
    diag=dict(status='skipped',steps=[],parameters=[n for n,p in module.named_parameters() if p.requires_grad],optimizer='AdamW',config=cfg)
    diag['optimizer_groups']=[dict(parameter_names=diag['parameters'],lr=cfg['lr'],weight_decay=cfg['weight_decay'])]
    result=base.clone()
    try:
        if not tokens['valid'].any():
            return result, diag

        anchor, target, mask = feedback_target(
            (base @ features.T).flatten(),
            feedback.detach(),
            reliability.detach(),
            cfg
        )

        if (
            mask.sum() < cfg['min_candidates']
            or torch.allclose(
                target, anchor,
                atol=1e-8,
                rtol=1e-6
            )
        ):
            with torch.no_grad():
                fixed_query, _ = module(
                    base,
                    patches,
                    tokens,
                    attention=attention,
                    global_feature=global_feature
                )

            diag['reason'] = 'insufficient feedback'
            diag['fallback'] = 'fixed_attribute_guidance'

            if (
                torch.isfinite(fixed_query).all()
                and float((fixed_query - base).norm())
                <= cfg['max_drift']
            ):
                return fixed_query.detach().clone(), diag

            diag['fallback'] = 'original_query'
            return base.clone(), diag
        optimizer=torch.optim.AdamW(module.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        for step in range(cfg['steps']):
            optimizer.zero_grad(set_to_none=True)
            q,info=module(base,patches,tokens,attention=attention,global_feature=global_feature)
            if not info['used'].any():return base.clone(),diag
            terms=losses(q,base,features,target,tokens,cfg)
            weights=dict(feedback=cfg['feedback_weight'],operation=cfg['operation_weight'],preservation=cfg['anchor_weight'])
            grads={}
            for name,term in terms.items():
                gs=torch.autograd.grad(term,list(module.parameters()),retain_graph=True,allow_unused=True)
                grads[name]=float(sum(g.square().sum() for g in gs if g is not None).sqrt())
            loss=sum(weights[n]*v for n,v in terms.items())
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward()
            gn={n:float(p.grad.norm()) if p.grad is not None else 0. for n,p in module.named_parameters()}
            if any(not torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None):raise FloatingPointError('nonfinite gradient')
            torch.nn.utils.clip_grad_norm_(module.parameters(),cfg['grad_clip']);optimizer.step()
            diag['steps'].append(dict(losses={n:float(v.detach()) for n,v in terms.items()},loss_gradient_norms=grads,parameter_gradient_norms=gn))
        with torch.no_grad():result,learned=module(base,patches,tokens,attention=attention,global_feature=global_feature)
        diag['learned_attention']=learned['attention'].cpu().tolist()
        diag['learned_contribution_norms']=learned['contributions'].norm(dim=-1).cpu().tolist()
        drift=float((result-base).norm());delta=sum((module.state_dict()[n]-v).square().sum() for n,v in initial.items()).sqrt()
        diag.update(status='updated',drift=drift,parameter_delta=float(delta),score_shift=float(((result-base)@features.T).norm()))
        if not torch.isfinite(result).all() or drift>cfg['max_drift']:raise FloatingPointError('query drift boundary')
        return result.detach().clone(),diag
    except (FloatingPointError,ValueError) as e:
        diag.update(status='reverted',reason=str(e));return base.clone(),diag
    finally:
        module.load_state_dict(initial)
        for p in module.parameters():p.grad=None
        diag['restored']=all(torch.equal(module.state_dict()[n],v) for n,v in initial.items())
