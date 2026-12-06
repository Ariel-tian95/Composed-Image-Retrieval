import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from unittest.mock import patch
import json
import tempfile
import contextlib
import io
import numpy as np
import torch
import run
from operations import build_tokens,rule_operations,load_vocabulary
from module import AMGM
from runtime import Runtime
from types import SimpleNamespace
from unittest.mock import Mock

class RuntimeTests(unittest.TestCase):
    def test_text_cache_provenance_and_patch_contract(self):
        import runtime as rt
        engine=Runtime.__new__(Runtime);engine.sha='checkpoint';engine.encoder_sources={'source':'pinned'};engine.device=torch.device('cpu')
        class Text(torch.nn.Module):
            def encode_text(self,t):
                value=torch.zeros(1,768);value[0,int(t[0,0])]=1;return value
        engine.model=Text();engine.tokenize=lambda texts:torch.tensor([[len(texts[0])%768]])
        with tempfile.TemporaryDirectory() as d:
            engine.cache=Path(d)
            first=engine.text('short sleeve');again=engine.text('short sleeve');other=engine.text('long sleeve')
            self.assertTrue(torch.equal(first,again));self.assertFalse(torch.equal(first,other))
            file=next(Path(d).glob('*.pt'));bad=torch.load(file,weights_only=True);bad['metadata']['checkpoint']='changed';torch.save(bad,file)
            restored=engine.text('short sleeve');self.assertTrue(torch.equal(first,restored))
        with patch.object(rt,'resolve_image',return_value=Path('fake')),patch.object(rt,'digest',return_value='hash'),patch.object(rt,'stable_transform_repr',return_value='transform'):
            engine.transform=lambda image:torch.zeros(3,224,224);engine.image_root=Path('.')
            class Visual:
                proj=torch.eye(768)
                def ln_post(self,x):return x
            engine.model.visual=Visual();engine.model.encode_image_tokens=lambda p:torch.ones(1,257,768)
            with tempfile.TemporaryDirectory() as d,patch.object(rt,'pil_load',return_value=None):
                engine.cache=Path(d);value=engine.local({'reference_id':'fake'});self.assertEqual(value.shape,(1,256,768));self.assertTrue(torch.equal(value,engine.local({'reference_id':'fake'})))

    def test_runtime_import(self):
        self.assertTrue(run.Runtime.__module__.endswith('runtime'))
        self.assertTrue(hasattr(run.Runtime,'local'))
    def test_no_real_patches_in_global_fixture(self):
        # Explicitly a mock engine: not a GPU, model or accuracy test.
        class Fake:
            def __init__(self,*args):self.device=torch.device('cpu');self.vocabulary=load_vocabulary(Path(run.__file__).parents[2]/'attribute_recognition/vocabulary.json');self.thresholds={};self.calls=0
            def frozen_versions(self):return {'frozen':(0,False)}
            def gallery(self,ids,extra):
                g=torch.Generator().manual_seed(33);self.features=torch.nn.functional.normalize(torch.randn(len(ids),768,generator=g),dim=-1)
                arrays={a:np.full((len(ids),len(v['classes'])),1/len(v['classes']),np.float32) for a,v in self.vocabulary.items()}
                for a,v in self.vocabulary.items():
                    if v['type']=='multi':self.thresholds[a]=[.9]*len(v['classes'])
                return self.features,arrays,{'synthetic':True}
            def encode_query(self,q):return self.features[0:1].clone()
            def local(self,q):return self.features[0:4][None].clone()
            def text(self,prompt):
                v=torch.zeros(768);v[sum(prompt.encode())%768]=1;return v
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'data/json').mkdir(parents=True);(root/'data/image_splits').mkdir();(root/'checkpoint').write_text('mock')
            ids=[str(i) for i in range(110)]
            (root/'data/image_splits/split.shirt.val.json').write_text(json.dumps(ids))
            raw=[dict(candidate='0',target='1',captions=['short sleeves','red'])]
            (root/'data/json/cap.shirt.val.json').write_text(json.dumps(raw))
            q=dict(query_id='mock',category='shirt',source_index=0,reference_id='0',caption_1='short sleeves',caption_2='red',composed_text='short sleeves')
            (root/'protocol.json').write_text(json.dumps(dict(protocol_sha256='mock',phases={'smoke_shirt':[q]})))
            argv=['run.py','--data',str(root/'data'),'--images',d,'--checkpoint',str(root/'checkpoint'),'--output',str(root/'out'),'--cache',str(root/'cache'),'--protocol',str(root/'protocol.json'),'--device','cpu']
            with patch.object(run,'Runtime',Fake),patch.object(run,'verify'),patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):run.main()
            m=json.loads((root/'out/smoke_shirt/metrics.json').read_text(encoding='utf-8'));self.assertEqual(set(m),{'A','D','E','F','G'});self.assertTrue(all(v['queries']==1 for v in m.values()))
            # Same signed source/config allows resume; no smaller evaluation subset.
            with patch.object(run,'Runtime',Fake),patch.object(run,'verify'),patch.object(sys,'argv',argv+['--resume']),contextlib.redirect_stdout(io.StringIO()):run.main()
            self.assertTrue((root/'out/smoke_shirt/paired_statistics.csv').exists())

if __name__=='__main__':unittest.main()
