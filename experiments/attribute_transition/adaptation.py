"""Per-query IVS update; audit source: pilot ivs_probe.py @ fefb717.

Independent implementation fixes attribute-only target, missing-evidence mass,
Top100-only retrieval and exception restoration. W_R uses weight_norm, so both
weight_g and weight_v are selected, never the computed .weight tensor.
"""
import time
import torch
import torch.nn.functional as F


def feedback_target(base_scores, feedback, reliability, cfg):
    anchor = torch.softmax(base_scores / cfg['temperature'], -1).detach()
    mask = reliability > 0
    target = anchor.clone()
    if int(mask.sum()) >= cfg['min_candidates']:
        # Keep unknown candidates' mass EXACTLY equal to original relevance.
        # Redistribute only the reliable subset's existing probability mass.
        target[mask] = anchor[mask].sum() * torch.softmax(
            base_scores[mask]/cfg['temperature'] + cfg['feedback_strength']*feedback[mask], -1)
    return anchor, target.detach(), mask


class IVSAdapter:
    def __init__(self, model, adapter, cfg):
        self.model = model; self.adapter = adapter; self.cfg = cfg
        model.eval().requires_grad_(False); adapter.eval().requires_grad_(False)
        self.params = dict((n,p) for n,p in adapter.named_parameters() if n in ('W_R.weight_g','W_R.weight_v'))
        if set(self.params) != {'W_R.weight_g','W_R.weight_v'}:
            raise ValueError('Expected audited legacy weight_norm W_R.weight_g/weight_v')
        self.original = {n:p.detach().clone() for n,p in self.params.items()}
        self.norm = torch.sqrt(sum(p.square().sum() for p in self.original.values())).clamp_min(1e-12)

    def restore(self):
        with torch.no_grad():
            for n,p in self.params.items():
                p.copy_(self.original[n]); p.grad = None; p.requires_grad_(False)

    def run(self, compose, features, feedback, reliability, no_anchor=False):
        start = time.perf_counter(); self.restore()
        diag = dict(status='skipped', gradient_norm=0., update_ratio=0., effective_weight_delta=0.,
                    query_drift=0., candidate_score_shift=0., steps=0, reason='insufficient feedback')
        base = None
        try:
            with torch.no_grad():
                base = F.normalize(compose().float(),dim=-1).detach()
                scores = (base @ features.T).flatten()
                effective = self.adapter.W_R.weight.detach().clone()
            anchor,target,mask = feedback_target(scores,feedback,reliability,self.cfg)
            diag['reliable_candidates'] = int(mask.sum())
            diag['target_kl'] = float(F.kl_div(anchor.clamp_min(1e-12).log(),target,reduction='sum'))
            if int(mask.sum()) < self.cfg['min_candidates'] or torch.allclose(target,anchor,atol=1e-8,rtol=1e-6):
                return base, diag
            for p in self.params.values(): p.requires_grad_(True)
            optimizer = torch.optim.Adam(list(self.params.values()),lr=self.cfg['lr'])
            for step in range(self.cfg['steps']):
                optimizer.zero_grad(set_to_none=True)
                q = F.normalize(compose().float(),dim=-1)
                logp = F.log_softmax((q@features.T).flatten()/self.cfg['temperature'],-1)
                magnitude = sum((p-self.original[n]).square().sum() for n,p in self.params.items())/self.norm.square()
                loss = F.kl_div(logp,target,reduction='sum') + self.cfg['magnitude_weight']*magnitude
                if not no_anchor: loss = loss + self.cfg['anchor_weight']*(q-base).square().sum()
                if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
                loss.backward()
                grads = [p.grad for p in self.params.values()]
                if any(g is None or not torch.isfinite(g).all() for g in grads): raise FloatingPointError('missing/nonfinite IVS gradients')
                grad = torch.sqrt(sum(g.square().sum() for g in grads))
                diag['gradient_norm'] = float(grad)
                if grad <= 0: raise FloatingPointError('zero IVS gradient')
                torch.nn.utils.clip_grad_norm_(list(self.params.values()),self.cfg['grad_clip'],error_if_nonfinite=True)
                optimizer.step()
                with torch.no_grad():
                    ratio = torch.sqrt(sum((p-self.original[n]).square().sum() for n,p in self.params.items()))/self.norm
                    # Project into a fixed trust region, independent of targets.
                    if not torch.isfinite(ratio): raise FloatingPointError('nonfinite parameter delta')
                    if ratio > self.cfg['max_update_ratio']:
                        for n,p in self.params.items():
                            p.copy_(self.original[n]+(p-self.original[n])*(self.cfg['max_update_ratio']/ratio))
                diag.update(steps=step+1,loss=float(loss.detach()))
            with torch.no_grad():
                updated = F.normalize(compose().float(),dim=-1).detach()
                drift = float((updated-base).norm())
                diag['pre_bound_query_drift'] = drift
                # Fixed unlabeled backtracking: enforce the query trust region
                # as well as the parameter trust region, never use target rank.
                for backtrack in range(self.cfg.get('max_backtracks',6)):
                    if not torch.isfinite(updated).all() or drift <= self.cfg['max_query_drift']: break
                    scale = min(.5,.8*self.cfg['max_query_drift']/drift)
                    for n,p in self.params.items():p.copy_(self.original[n]+(p-self.original[n])*scale)
                    updated = F.normalize(compose().float(),dim=-1).detach()
                    drift = float((updated-base).norm());diag['backtracks']=backtrack+1
                if not torch.isfinite(updated).all() or drift > self.cfg['max_query_drift']:
                    raise FloatingPointError('nonfinite/excessive query drift')
                delta = float((self.adapter.W_R.weight-effective).norm())
                if delta <= 0 or drift <= self.cfg['min_query_drift']: raise FloatingPointError('update did not affect query')
                diag.update(status='updated',reason='',query_drift=drift,effective_weight_delta=delta,
                    update_ratio=float(torch.sqrt(sum((p-self.original[n]).square().sum() for n,p in self.params.items()))/self.norm),
                    candidate_score_shift=float(((updated-base)@features.T).norm()))
            return updated,diag
        except (FloatingPointError, RuntimeError) as exc:
            if base is None: raise
            diag.update(status='reverted', reason=str(exc))
            if torch.cuda.is_available(): torch.cuda.empty_cache()
            return base,diag
        finally:
            self.restore(); diag['seconds'] = time.perf_counter()-start
