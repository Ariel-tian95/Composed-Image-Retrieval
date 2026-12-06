"""Cold delivery validation; explicitly not execution of GPU Notebook cells."""
import argparse
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import nbformat
import bootstrap
from feature_cache import digest

def validate(package,output):
    archive=package/'amgm_resources.zip';receipt=json.loads((package/'receipt.json').read_text(encoding='utf-8'))
    if digest(archive)!=receipt['archive_sha256']:raise ValueError('Archive hash')
    notebook=nbformat.read(package/'attribute_guidance_kaggle.ipynb',as_version=4);nbformat.validate(notebook)
    cells=[c for c in notebook.cells if c.cell_type=='code']
    for c in cells:compile(c.source,'<notebook>','exec')
    with tempfile.TemporaryDirectory() as temp:
        stage=Path(temp)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (stage/name).resolve().is_relative_to(stage.resolve()):raise ValueError('Unsafe path')
            z.extractall(stage)
            manifest=json.loads((stage/'amgm_manifest.json').read_text(encoding='utf-8'))
            if set(z.namelist())!={r['path'] for r in manifest['files']}|{'amgm_manifest.json'}:raise ValueError('Unexpected archive files')
        if digest(stage/'amgm_manifest.json')!=receipt['manifest_sha256']:raise ValueError('Manifest hash')
        if receipt['manifest_sha256'] not in cells[0].source:raise ValueError('Notebook manifest binding')
        for r in manifest['files']:
            if digest(stage/r['path'])!=r['sha256']:raise ValueError(r['path'])
        cmd=[sys.executable,'-B','-m','unittest','discover','-s','experiments/attribute_guidance/tests','-v']
        tests=subprocess.run(cmd,cwd=stage,capture_output=True,text=True,encoding='utf-8',errors='replace')
        output.parent.mkdir(parents=True,exist_ok=True)
        (output.parent/'cold_tests.txt').write_text(tests.stdout+tests.stderr,encoding='utf-8')
        if tests.returncode:raise RuntimeError(tests.stderr)
        code="import sys,pathlib,json;sys.path.insert(0,'experiments/attribute_guidance');import bootstrap;from protocol import verify;p=json.loads(pathlib.Path('experiments/attribute_transition/protocol_frozen.json').read_text(encoding='utf-8'));verify(p,pathlib.Path('annotations'))"
        preflight=subprocess.run([sys.executable,'-B','-c',code],cwd=stage,capture_output=True,text=True)
        if preflight.returncode:raise RuntimeError(preflight.stderr)
        report=dict(receipt,cold_unpack_paths_and_hashes=True,cold_unit_tests_passed=True,cold_protocol_preflight=True,code_cells=len(cells),gpu_notebook_executed=False,notebook_visual_review=False)
        output.write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();validate(a.package,a.output)
