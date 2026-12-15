"""Original V6 parser and inference-only class, extracted from ast_penalty_v6.py."""
import re
import numpy as np
PRIMARY_WEIGHT = .005
SENSITIVITY = (.001, .0025, .01, .02)
MIN_SUPPORT = 8
MIN_PRECISION = .90
MIN_MARGIN = .30
CUTS = (.70,.80,.85,.90,.95,.97,.99)
SLEEVE_ORDER = {'Sleeveless':0,'Short Sleeves':1,'Long Sleeved':2}
ATTR = {
 'sleeve':r'\b(?:sleeves?|sleeved|sleeveless)\b',
 'color':r'\b(?:colou?rs?|shades?|tones?|black|white|red|blue|green|pink|yellow|purple|brown|orange|gray|grey|navy|silver|gold|cream|ivory|beige|burgundy|teal|coral)\b',
 'neckline':r'\b(?:necklines?|necks?|collars?|collared|turtlenecks?|halter)\b',
}
NEG = r"\b(?:not|never|no|without|except|rather than|instead of|don't|doesn't|cannot)\b"
KEEP = r'\b(?:keep|keeps|keeping|retain|retains|retain(?:ing)?|preserve|preserves|maintain|maintains|same|unchanged)\b'
NOUN = {'sleeve':r'\b(?:sleeve(?:\s+length)?|sleeves)\b','color':r'\bcolou?r\b','neckline':r'\b(?:neckline|neck\s+shape|collar)\b'}

def parse_constraints(captions, classes):
    """High precision rules, not a complete semantic parser. Conflicts abstain."""
    votes={a:set() for a in classes}; blocked=set(); audit=[]
    if isinstance(captions,str): captions=[captions]
    for text in captions:
        for c in re.split(r'[;,.!?]|\b(?:and|but|while|whereas)\b',str(text).lower()):
            c=c.strip(); found=[a for a in classes if re.search(ATTR[a],c)]
            if not found: continue
            if re.search(NEG,c) or len(found)!=1:
                blocked.update(found); audit.append([c,'abstain_negated_or_multi_attribute']);continue
            a=found[0]; decisions=set(); noun=NOUN[a]
            fill=r'(?:\s+(?:the|its|their|original|existing|current|same|remain|remains|stays|is|are|be|should))*\s+'
            if re.search(KEEP+fill+noun,c) or re.search(noun+fill+KEEP,c):
                decisions.add(('keep',''))
            if a=='sleeve':
                for word,verb,direction in [('shorter','shorten','shorter'),('longer','lengthen','longer')]:
                    if re.search(r'\b'+word+r'\s+(?:length\s+)?sleeves?\b',c) or re.search(r'\bsleeves?'+fill+word+r'\b',c) or re.search(r'\b'+verb+fill+r'sleeves?\b',c):
                        decisions.add(('direction',direction))
                for rx,value in [(r'\bsleeveless\b','Sleeveless'),(r'\bshort[- ]sleeve(?:d|s)?\b','Short Sleeves'),(r'\blong[- ]sleeve(?:d|s)?\b','Long Sleeved')]:
                    if re.search(rx,c): decisions.add(('target',value))
                # A modifier of the length/shape of an already named sleeve is not a simple target.
                if re.search(r'\b(?:cap|elbow|three[- ]quarter|3/4|puff|bell|flared|wider|narrower)\b',c):
                    decisions={d for d in decisions if d[0]=='keep'}
            elif a=='color':
                # No brightness/hue-distance reasoning from a four-class categorical model.
                # Only explicit 'color to X' or 'color is X', not arbitrary mentions of X.
                for value in classes[a]:
                    if re.search(r'\bcolou?r\s+(?:to|is|be)\s+'+re.escape(value.lower())+r'\b',c) and not re.search(r'\b(?:lighter|darker|brighter|paler|shade|tone|light|dark|deep|multi)\b',c):
                        decisions.add(('target',value))
            elif a=='neckline':
                for rx,value in [(r'\bv[- ]neck\b','V-Necks'),(r'\bround neck\b','Round Neck'),(r'\bsweetheart neckline\b','Sweetheart Neckline'),(r'\bturtlenecks?\b','Turtlenecks'),(r'\boff[- ]the[- ]shoulder\b','Off The Shoulder')]:
                    if re.search(rx,c) and re.search(r'\b(?:has|have|with|make|change|is)\b',c) and not re.search(r'\b(?:higher|lower|deeper|wider|narrower|more|less)\b',c):
                        decisions.add(('target',value))
            decisions={d for d in decisions if d[0]!='target' or d[1] in classes[a]}
            # Preserve vs target may be compatible in reality, but no reference-dependent guess here.
            if len(decisions)>1: blocked.add(a)
            votes[a].update(decisions);audit.append([c,sorted(decisions) if decisions else 'abstain_unsupported'])
    return {a:next(iter(v)) for a,v in votes.items() if len(v)==1 and a not in blocked},audit


class PenaltyAST:
    """Standalone postprocessor. State cache uses candidate global CLIP features, not composed query vectors."""
    def __init__(self,gallery_ids,states,h,gates):
        self.ids=list(map(str,gallery_ids)); self.lookup={x:i for i,x in enumerate(self.ids)}
        if len(self.lookup)!=len(self.ids):raise ValueError('Duplicate gallery IDs')
        self.classes={a:list(s['classes']) for a,s in states.items()};self.gates=gates;self.confirmed={}
        for a,cl in self.classes.items():
            v=np.asarray(h[a],float)
            if v.shape!=(len(self.ids),len(cl)) or not np.isfinite(v).all():raise ValueError('Invalid attribute state cache')
            top=v.argmax(1);score=v.max(1);gap=score-np.sort(v,axis=1)[:,-2]
            cut=np.array([gates.get(a,{}).get(cl[j],np.inf) for j in top]); labels=np.array([cl[j] for j in top],dtype=object)
            labels[(score<cut)|(gap<MIN_MARGIN)]='UNKNOWN';self.confirmed[a]=labels

    def inspect(self,reference_id,candidate_ids,captions):
        """Return per-candidate violation mask and evidence; abstain if not supported."""
        ix=np.array([self.lookup[str(x)] for x in candidate_ids],dtype=int)
        ref=self.lookup.get(str(reference_id));ops,audit=parse_constraints(captions,self.classes)
        violations=np.zeros(len(ix),bool);reasons={}
        for a,(op,value) in ops.items():
            c=self.confirmed[a][ix];known=c!='UNKNOWN';r='UNKNOWN' if ref is None else self.confirmed[a][ref]
            bad=np.zeros(len(ix),bool)
            if op=='keep' and r!='UNKNOWN':bad=known&(c!=r)
            elif op=='direction' and a=='sleeve' and r in SLEEVE_ORDER:
                cv=np.array([SLEEVE_ORDER.get(x,-1) for x in c]);rv=SLEEVE_ORDER[r]
                # Same category is ambiguous: may still be shorter/longer within a coarse bin.
                bad=known&((cv>rv) if value=='shorter' else (cv<rv))
            elif op=='target':bad=known&(c!=value)
            if bad.any():reasons[a]={'operation':op,'value':value,'reference_state':str(r),'positions':np.flatnonzero(bad).tolist()}
            violations|=bad
        return violations,ops,reasons,audit

    @staticmethod
    def apply(base_scores,violations,weight=PRIMARY_WEIGHT):
        """No positive bonus, no cumulative penalties. Returns indices of original candidate list."""
        base=np.asarray(base_scores,dtype=np.float64);v=np.asarray(violations,dtype=bool)
        if base.ndim!=1 or base.shape!=v.shape or not np.isfinite(base).all() or not np.isfinite(weight) or weight<0:raise ValueError('Invalid candidate scores or penalty')
        if np.any(base[1:]>base[:-1]+1e-9):raise ValueError('Input must already be sorted by descending retrieval score')
        new=base-weight*v
        assert np.all(new<=base) and np.array_equal(new[~v],base[~v])
        return np.argsort(-new,kind='stable'),new

    def rerank(self,reference_id,candidate_ids,base_scores,captions,weight=PRIMARY_WEIGHT):
        if len(candidate_ids)!=len(base_scores) or len(set(map(str,candidate_ids)))!=len(candidate_ids):raise ValueError('Candidate alignment mismatch')
        bad,ops,reasons,audit=self.inspect(reference_id,candidate_ids,captions)
        order,scores=self.apply(base_scores,bad,weight)
        return {'order':order,'scores':scores,'violations':bad,'operations':ops,'reasons':reasons,'audit':audit}


def selftest():
    classes={'sleeve':list(SLEEVE_ORDER),'color':['Black','White','Red','Blue'],'neckline':['Round Neck','V-Necks']}
    assert parse_constraints(['shorter sleeves'],classes)[0]=={'sleeve':('direction','shorter')}
    assert parse_constraints(['sleeves are longer'],classes)[0]=={'sleeve':('direction','longer')}
    assert parse_constraints(['longer dress with sleeves'],classes)[0]=={}
    assert parse_constraints(['same color and shorter sleeves'],classes)[0]=={'sleeve':('direction','shorter'),'color':('keep','')}
    assert parse_constraints(['not short sleeves'],classes)[0]=={}
    assert parse_constraints(['shorter sleeves','longer sleeves'],classes)[0]=={}
    assert parse_constraints(['is a brighter color'],classes)[0]=={}
    assert parse_constraints(['has long sleeves'],classes)[0]=={'sleeve':('target','Long Sleeved')}
    assert parse_constraints(['change the color to red'],classes)[0]=={'color':('target','Red')}
    s={'sleeve':{'classes':classes['sleeve']}}; h={'sleeve':np.array([[0,1,0],[0,0,1],[1,0,0],[0,1,0],[.34,.33,.33]])}
    a=PenaltyAST(['r','long','none','same','uncertain'],s,h,{'sleeve':{k:.8 for k in classes['sleeve']}})
    d=a.rerank('r',['long','none','same','uncertain'],[.5,.499,.498,.497],['shorter sleeves'])
    assert d['violations'].tolist()==[True,False,False,False]
    assert np.allclose(d['scores'],[.495,.499,.498,.497]) and list(d['order'])==[1,2,3,0]
    assert not a.inspect('r',['long'],['longer sleeves'])[0][0]
    assert not a.inspect('uncertain',['long'],['shorter sleeves'])[0][0]
    assert np.array_equal(a.rerank('r',['long','none'],[.5,.499],['same sleeve length'],weight=0)['order'],[0,1])


