"""Inspect notebook schema, every archive hash and cold extracted preflight."""
import bootstrap
import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import nbformat
from feature_cache import digest
from common import write_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--delivery',type=Path,default=bootstrap.ROOT/'delivery');a=p.parse_args()
    notebook=nbformat.read(a.delivery/'attribute_transition_kaggle.ipynb',as_version=4);nbformat.validate(notebook)
    code=[c.source for c in notebook.cells if c.cell_type=='code']
    for c in code:compile(c,'<kaggle-cell>','exec')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with zipfile.ZipFile(a.delivery/'transition_resources.zip') as archive:
            for name in archive.namelist():
                if not (root/name).resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe archive member')
            archive.extractall(root)
        manifest=root/'transition_resource_manifest.json';assert digest(manifest) in code[0]
        records=json.loads(manifest.read_text(encoding='utf-8'))['files']
        for r in records:assert digest(root/r['path'])==r['sha256'],r['path']
        expected={r['path'] for r in records}|{manifest.name}
        actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file()}
        assert actual==expected
        command=[sys.executable,str(root/'experiments/attribute_transition/run.py'),'--data',str(root/'annotations'),
            '--checkpoint',str(root/'unused-checkpoint'),'--protocol',str(root/'experiments/attribute_transition/protocol_frozen.json'),
            '--output',str(root/'analysis'),'--cache',str(root/'cache'),'--preflight-only']
        result=subprocess.run(command,cwd=root,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
        if result.returncode:raise RuntimeError(result.stdout+result.stderr)
        preflight=json.loads((root/'analysis/preflight.json').read_text())
    report=dict(status='passed',notebook_schema=True,compiled_code_cells=len(code),
        verified_archive_files=len(records),cold_extracted_preflight=preflight,
        archive_sha256=digest(a.delivery/'transition_resources.zip'),
        notebook_sha256=digest(a.delivery/'attribute_transition_kaggle.ipynb'),
        full_notebook_execution=False,reason='Kaggle GPU and original FashionIQ images unavailable locally',
        visual_notebook_inspection=False)
    write_json(Path(__file__).parent/'evidence/delivery_validation.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
