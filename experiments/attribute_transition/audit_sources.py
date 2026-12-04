"""Read-only source audit. No third-party implementation is installed or copied."""
import bootstrap
import json
import subprocess
import urllib.request
from pathlib import Path
from common import write_json

def main():
    repos=['jjungyujin/SoFT','Pter61/context-i2w','daiqing98/NeurIPS2024-Easy-Regional-Contrastive-Learning-of-Expressive-Fashion-Representations','360CVGroup/FG-CLIP','kdariina/CLIP-not-BoW-unimodally']
    records=[]
    for repo in repos:
        try:
            line=subprocess.check_output(['git','ls-remote','https://github.com/'+repo+'.git','HEAD'],text=True).strip()
            commit=line.split()[0]
            record=dict(repository=repo,commit=commit,usage='concept/reference only; no source copied')
            for name in ('README.md','LICENSE','src/prompt.py','src/compute_results.py') if repo=='jjungyujin/SoFT' else ('README.md',):
                url=f'https://raw.githubusercontent.com/{repo}/{commit}/{name}'
                try:
                    with urllib.request.urlopen(url,timeout=30) as response:text=response.read().decode('utf-8')
                    record.setdefault('inspected',[]).append(dict(path=name,sha256=__import__('hashlib').sha256(text.encode()).hexdigest(),url=url))
                    if name=='README.md':record['readme_excerpt']=text[:12000]
                    if name=='LICENSE':record['license_excerpt']=text[:2000]
                except Exception as exc:record.setdefault('unavailable',[]).append(dict(path=name,error=str(exc)))
            records.append(record);print(repo,commit,flush=True)
        except Exception as exc:records.append(dict(repository=repo,error=str(exc)))
    write_json(Path(__file__).parent/'evidence/external_sources.json',records)

if __name__=='__main__':main()
