"""Inspect prior CPU evidence JSON without labels or rankings, no formal retrieval."""
import argparse
from collections import Counter
from pathlib import Path
from .io_utils import read,save,split,digest


def audit(path,cfg):
    rows=read(path); cats=Counter(); splits=Counter(); empty=both=bad_split=0
    for r in rows:
        captions=r['captions'];cats[r['cat']]+=1;splits[split(r['ref'],cfg)]+=1
        bad_split+=split(r['ref'],cfg)!=r['split']
        empty+=not all(x.strip() for x in captions);both+=not any(x.strip() for x in captions)
    return {'kind':'metadata-only; not feature/retrieval results','input_sha256':digest(path),'queries':len(rows),'categories':dict(cats),'splits':dict(splits),'split_mismatch':bad_split,'has_blank_clause':empty,'both_blank':both,'text_input_eligible':len(rows)-both,'max_words':max(len(' '.join(r['captions']).split()) for r in rows),'max_characters':max(len(' '.join(r['captions'])) for r in rows)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evidence',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();save(a.out,audit(a.evidence,read(Path(__file__).parent/'configs/protocol.json')))
