"""Notebook/source consistency and synthetic original-vs-fixed execution."""
import ast
from contextlib import ExitStack, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from common import STUDY
import sleeve_pilot


def historical():
    return json.loads((STUDY/'evidence/kaggle_20261203/notebook09a6e8d667.ipynb').read_text(encoding='utf-8'))


class NotebookTests(unittest.TestCase):
    def test_sources_are_written_fixed_before_any_run(self):
        import nbformat
        notebook=nbformat.read(STUDY/'sleeve_kaggle.ipynb',as_version=4)
        nbformat.validate(notebook)
        source=notebook.cells[3].source
        with tempfile.TemporaryDirectory() as tmp:
            repo=Path(tmp); data=repo/'data'; data.mkdir()
            import os
            with patch.dict(os.environ,{},clear=False):
                namespace=dict(repo=repo,data=data,os=os)
                exec(compile(source,'<source-cell>','exec'),namespace)
            for name in namespace['sources']:
                self.assertEqual((repo/'experiments/pilot_study/scripts'/name).read_text(encoding='utf-8'),
                                 (STUDY/'scripts'/name).read_text(encoding='utf-8'))
            self.assertIn('def stable_transform_repr',namespace['sources']['feature_cache.py'])
            self.assertIn('load_probability_cache',namespace['sources']['sleeve_pilot.py'])
        self.assertNotIn('unlink(',notebook.cells[8].source)
        for index in (4,5):
            self.assertEqual(notebook.cells[index].outputs,historical()['cells'][index]['outputs'])

    def test_default_experiment_matches_original_execution(self):
        original=types.ModuleType('original_sleeve')
        sources=ast.literal_eval(ast.parse(''.join(historical()['cells'][3]['source'])).body[0].value)
        exec(compile(sources['sleeve_pilot.py'],'<historical-sleeve>','exec'),original.__dict__)
        ids=[f'i{i}' for i in range(6346)]
        rows=[dict(query_id=str(i),source_index=i,reference_id='i0',target_id=f'i{i+1}',
                   caption_1='long sleeves',caption_2='',composed_text='query') for i in range(40)]
        class Model:
            visual=types.SimpleNamespace(input_resolution=224)
            logit_scale=torch.tensor(0.)
            def requires_grad_(self,value):return self
            def encode_text(self,tokens):return torch.eye(768)[:len(tokens)]
            def encode_image_tokens(self,pixels):return torch.ones(len(pixels),1,768)
            def encode_text_img_retrieval(self,*args,**kwargs):return torch.eye(768)[:1]
        class Adapter:
            def requires_grad_(self,value):return self
            def __call__(self,*args):return torch.ones(1,768)
        def tokenize(texts):return torch.ones(len(texts),3,dtype=torch.long)
        def cache(model,names,*args):
            f=torch.zeros(len(names),768)
            for i,name in enumerate(names):f[i,int(name[1:])%4]=1
            return f,True
        modules={'model.clip':types.SimpleNamespace(_transform=lambda *a,**k:lambda image:torch.ones(3,2,2)),
                 'third_party.open_clip.clip':types.SimpleNamespace(tokenize=tokenize)}
        class FakeB:
            provenance={'backend':'synthetic memberb test'}
            def __init__(self,*args):pass
            def predict_features(self,features):
                return [{a:dict(value='Long Sleeved',confidence=.8,status='predicted',
                         probabilities={'Long Sleeved':.8,'Short Sleeves':.1,'Sleeveless':.1})
                         for a in ('category','color','sleeve_length','neckline','pattern','material_texture')}
                        for _ in features]
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.dict('sys.modules',modules))
            stack.enter_context(patch.object(torch.cuda,'is_available',return_value=True))
            stack.enter_context(patch.object(torch.cuda,'synchronize',return_value=None))
            stack.enter_context(patch.object(torch.cuda,'get_device_name',return_value='synthetic'))
            stack.enter_context(patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self))
            for count in (2,32):
                payloads=[]
                for label,module in [('original',original),('fixed',sleeve_pilot),('memberb',sleeve_pilot)]:
                    out=Path(tmp)/label/str(count); (out/'cache').mkdir(parents=True)
                    with ExitStack() as runtime, redirect_stdout(io.StringIO()):
                        values=dict(RESULTS=out,expected_data_paths=lambda category:{'gallery_split':Path('split'),'images':Path('images')},
                                    read_fashion_queries=lambda category:rows,load_json=lambda path:ids,
                                    resolve_image=lambda directory,image_id:Path(image_id),
                                    load_context_model=lambda *args:(Model(),Adapter(),None),
                                    image_cache=cache,pil_load=lambda path:None,
                                    digest=lambda path:'155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4')
                        for name,value in values.items():runtime.enter_context(patch.object(module,name,value))
                        argv=['pilot','--checkpoint','fake','--queries',str(count)]
                        if label == 'memberb':
                            argv+=['--attribute-backend','memberb']
                            runtime.enter_context(patch('memberb_adapter.MemberB',FakeB))
                        runtime.enter_context(patch('sys.argv',argv))
                        module.main()
                    metrics=json.loads((out/'metrics.json').read_text())
                    if label == 'memberb':
                        self.assertEqual(metrics['attribute_backend'],'memberb')
                        self.assertEqual(metrics['methods']['A']['queries'],count)
                        attrs=json.loads((out/'memberb_gallery_attributes.json').read_text())
                        self.assertEqual(len(attrs['predictions']),6346)
                        self.assertEqual(len(attrs['predictions'][0]),6)
                        continue
                    payloads.append({name:(out/name).read_bytes() for name in
                        ['sample32.csv','rankings.csv','constraint_evidence.csv','attribute_predictions.csv','evaluation_private/target_rank_changes.csv']})
                    payloads[-1]['methods']=metrics['methods']
                self.assertEqual(payloads[0],payloads[1])


if __name__=='__main__':unittest.main()
