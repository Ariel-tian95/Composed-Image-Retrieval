"""Stage existing heads/annotations, fetch ONLY missing small official metadata.

Never downloads images, encoders or head weights. Does not modify old worktrees.
"""
import bootstrap
import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from feature_cache import digest
from common import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--existing-data',type=Path,required=True);p.add_argument('--heads',type=Path,required=True)
    a=p.parse_args();root=bootstrap.ROOT;destination=root/'local_assets/fashion-iq';audit=[]
    frozen=json.loads((root/'attribute_recognition/frozen_heads.json').read_text(encoding='utf-8'))
    for attr,r in frozen['models'].items():
        source=a.heads/Path(r['file']).name;target=root/'attribute_recognition'/r['file']
        if digest(source)!=r['sha256']:raise ValueError('Head mismatch '+attr)
        target.parent.mkdir(exist_ok=True);shutil.copy2(source,target)
        audit.append(dict(kind='head',attribute=attr,path=str(target),sha256=digest(target)))
    commit='f71b16c3b09ef03b02c0fed160fa072fb3b8aa16'
    for cat in ('shirt','dress','toptee'):
        for directory,name,remote in [('json',f'cap.{cat}.val.json','captions'),('image_splits',f'split.{cat}.val.json','image_splits')]:
            target=destination/directory/name;target.parent.mkdir(parents=True,exist_ok=True)
            source=a.existing_data/directory/name
            if target.exists():origin='existing staged metadata'
            elif source.exists():shutil.copy2(source,target);origin=str(source)
            else:
                origin=f'https://raw.githubusercontent.com/XiaoxiaoGuo/fashion-iq/{commit}/{remote}/{name}'
                with urllib.request.urlopen(origin,timeout=30) as response:payload=response.read()
                json.loads(payload);target.write_bytes(payload)
            audit.append(dict(kind='annotation',path=str(target),origin=origin,sha256=digest(target)))
    write_json(Path(__file__).parent/'evidence/local_resources.json',audit)
    print(destination)

if __name__=='__main__':main()
