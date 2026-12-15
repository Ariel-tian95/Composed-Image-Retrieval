"""跨平台工具合成故障测试；不作为真实模型、速度或一致性实验结果。"""
from pathlib import Path
import copy, hashlib, json, tempfile, unittest, zipfile
from model_hashes import scan, compare, validate
from platform_common import canonical_row, compare_rows, kaggle_segment
from vlm_common import P, identity

def synthetic_row(i=0,raw='synthetic {"color":["red"]}'):
    js=P['parse_json'](raw)
    return dict(category='dress',index=i,candidate='SYNTHETIC_REF_'+str(i),captions=['synthetic one','synthetic two'],raw=raw,json=js,parsed=js is not None,description=P['describe'](js,'dress'))

class PlatformTests(unittest.TestCase):
    def test_output_levels_are_separately_compared(self):
        a=[synthetic_row()]; b=[synthetic_row(raw='different-prefix {"color":["red"]}')]
        r=compare_rows(a,b,'dress',0,1)
        self.assertEqual((r['exact_raw_matches'],r['json_matches'],r['description_matches']),(0,1,1))
    def test_missing_and_duplicate_queries_rejected(self):
        row=synthetic_row()
        for right in ([],[row,row]):
            with self.assertRaises(ValueError): compare_rows([row],right,'dress',0,1)
    def test_reference_and_caption_order_rejected(self):
        row=synthetic_row()
        for field,value in [('candidate','DIFFERENT_REF'),('captions',row['captions'][::-1])]:
            other={**row,field:value}
            with self.assertRaises(ValueError): compare_rows([row],[other],'dress',0,1)
    def test_modified_description_not_accepted_as_original(self):
        with self.assertRaises(ValueError): canonical_row({**synthetic_row(),'description':'edited'},'dress')
    def test_hash_comparison_preserves_real_declared_revisions(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'config.json').write_text('{"test_only":true}')
            (root/'model.safetensors').write_bytes(b'SYNTHETIC, NOT REAL MODEL WEIGHTS')
            a=scan(root,declared_revision='synthetic-revision-A',source='合成测试')
            b=scan(root,declared_revision='synthetic-revision-B',source='合成测试')
            report=compare(a,b)
            self.assertTrue(report['inference_files_equal']); self.assertFalse(report['revision_strings_equal'])
            self.assertEqual(report['left_declared_revision'],'synthetic-revision-A')
            (root/'configuration.json').write_text('{"test_only":"auxiliary"}')
            c=scan(root,declared_revision='synthetic-revision-B',source='合成测试')
            self.assertFalse(compare(a,c)['all_files_equal']); self.assertTrue(compare(a,c)['inference_files_equal'])
            (root/'config.json').write_text('{"test_only":"changed"}')
            self.assertFalse(compare(a,scan(root,source='合成测试'))['inference_files_equal'])
    def test_fingerprint_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); (root/'config.json').write_text('{}'); (root/'model.safetensors').write_bytes(b'SYNTHETIC')
            f=scan(root,source='合成测试'); f['files'][0]['sha256']='0'*64
            with self.assertRaises(ValueError): validate(f)
    def test_legacy_kaggle_segment_member_hash_enforced(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); records=[synthetic_row()]
            payload=json.dumps(records).encode(); ranks=b'SYNTHETIC CSV'; features=b'SYNTHETIC NPZ'
            h=lambda v:hashlib.sha256(v).hexdigest()
            meta=dict(version=P['VERSION'],category='dress',start=0,end=1,n=1,parsed=1,descriptions_sha=h(payload),ranks_sha=h(ranks),vlm_features_sha=h(features),generation={'test_only':True})
            def write(path,body):
                with zipfile.ZipFile(path,'w') as z:
                    for n,v in [('meta.json',json.dumps(meta).encode()),('descriptions.json',body),('ranks.csv',ranks),('vlm_features.npz',features)]: z.writestr(n,v)
            path=root/'synthetic.zip'; write(path,payload)
            self.assertEqual(kaggle_segment(path)['rows'][0]['index'],0)
            write(path,payload+b' ')
            with self.assertRaises(ValueError): kaggle_segment(path)

if __name__=='__main__': unittest.main(verbosity=2)
