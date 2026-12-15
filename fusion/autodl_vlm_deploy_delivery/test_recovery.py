"""仅使用明确标记的合成输出验证数据安全，不构成真实VLM性能证据。"""
from pathlib import Path
import copy, json, os, subprocess, sys, tempfile, unittest
from unittest.mock import patch
from vlm_common import P, Store, atomic, identity, read, read_export, validate_query, write_export

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.root=Path(self.temp.name)
        self.run={'test_only':'合成测试，非真实模型输出','generation':{'revision':'synthetic-test','batch_size':1}}
        self.q={'category':'dress','index':0,'candidate':'SYNTHETIC_REF','captions':['test first','test second']}
        self.raw='synthetic prefix {"color":["Red","Blue","White"],"sleeve":"Long Sleeve","length":"short","silhouette":"fitted","details":["buttons","lace","bow","unused"],"neckline":"v-neck"} suffix'
        self.store=Store(self.root/'run',self.run)
    def tearDown(self): self.temp.cleanup()
    def test_exact_original_description_rules(self):
        r=self.store.save(self.q,self.raw)
        self.assertEqual(r['description'],'a photo of a red blue long sleeve short fitted dress with buttons, lace, bow, v-neck , dress')
        self.assertEqual(P['describe'](None,'toptee'),'a photo of a top , top')
    def test_restart_keeps_completed_record(self):
        original=self.store.save(self.q,self.raw)
        resumed=Store(self.store.root,copy.deepcopy(self.run))
        self.assertEqual(resumed.load(self.q),original)
        self.assertEqual(resumed.save(self.q,self.raw),original)
        with self.assertRaises(ValueError): resumed.save(self.q,'different')
    def test_crash_before_rename_never_publishes_partial_record(self):
        with patch('vlm_common.os.replace',side_effect=OSError('合成断电故障')):
            with self.assertRaises(OSError): self.store.save(self.q,self.raw)
        self.assertIsNone(self.store.load(self.q))
        self.store.save(self.q,self.raw)
        self.assertIsNotNone(Store(self.store.root,self.run).load(self.q))
    def test_tamper_is_rejected_even_if_json_decodes(self):
        self.store.save(self.q,self.raw); path=self.store.path('dress',0)
        row=read(path); row['description']='tampered'; atomic(path,row)
        with self.assertRaises(ValueError): self.store.load(self.q)
    def test_recomputed_checksum_cannot_change_parse_rules(self):
        row=self.store.save(self.q,self.raw); row['description']='tampered'
        row['record_sha256']=identity({k:v for k,v in row.items() if k!='record_sha256'})
        atomic(self.store.path('dress',0),row)
        with self.assertRaises(ValueError): self.store.all()
    def test_mixed_model_and_batch_configuration_rejected(self):
        for key,value in [('revision','another-real-revision'),('batch_size',2)]:
            other=copy.deepcopy(self.run); other['generation'][key]=value
            with self.assertRaises(ValueError): Store(self.store.root,other)
    def test_reference_and_caption_order_must_match(self):
        self.store.save(self.q,self.raw)
        q=copy.deepcopy(self.q); q['captions'].reverse()
        with self.assertRaises(ValueError): self.store.load(q)
    def test_target_information_is_not_an_inference_input(self):
        q={**self.q,'target':'SYNTHETIC_TARGET'}
        with self.assertRaises(ValueError): validate_query(q)
    def test_backup_recovers_missing_200_boundary_after_crash(self):
        for i in range(201): self.store.save({**self.q,'index':i},self.raw)
        self.store.repair_backups()
        package=read_export(self.store.backups/'backup_00200.zip')
        self.assertEqual(len(package['payload']['records']),200)
        self.store.backup(force=True)
        self.assertEqual(len(read_export(self.store.backups/'backup_00201.zip')['payload']['records']),201)
    def test_duplicate_export_and_conflicting_overwrite_rejected(self):
        row=self.store.save(self.q,self.raw); dest=self.root/'export.zip'
        with self.assertRaises(ValueError): write_export(dest,self.run,[row,row])
        write_export(dest,self.run,[row]); self.assertEqual(read_export(dest)['payload']['records'],[row])
        other=self.store.save({**self.q,'index':1},self.raw)
        with self.assertRaises(ValueError): write_export(dest,self.run,[other])
    def test_truncated_record_never_skipped(self):
        self.store.save(self.q,self.raw); self.store.path('dress',0).write_text('{',encoding='utf-8')
        with self.assertRaises(ValueError): self.store.all()
    def test_unparsed_output_retains_original_fallback(self):
        r=self.store.save(self.q,'synthetic non-JSON')
        self.assertFalse(r['parsed']); self.assertIsNone(r['json'])
        self.assertEqual(r['description'],'a photo of a dress , dress')

if __name__=='__main__': unittest.main(verbosity=2)
