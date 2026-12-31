"""Artificial native-model equivalence and two-session provenance/scope checks."""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from uavdamage.experiments.rtmdet import run_uav_rtmdet_split as split
from uavdamage.experiments.rtmdet import uav_rtmdet_experiment as exp


def artificial_fixture(root, mode):
    """Deliberately separate from the production CLI; never opens UAV assets/state."""
    root = Path(root).resolve()
    exp.require(root.is_relative_to(Path(tempfile.gettempdir()).resolve())
                and root.name.startswith('RTMDET_ARTIFICIAL_'), 'Temporary artificial root required')
    exp.require(exp.read_json(root / 'artificial_only.json') == {'artificial_only': True}, 'Fixture marker required')
    c = exp.load_config()
    folds, targets = [], {}
    for i in range(5):
        folder = root / f'artificial_data_{i}'
        folder.mkdir(exist_ok=True)
        rows = []
        for j in range(3):
            sid = f'artificial_{i}_{j}'
            mask = np.zeros((160,160),dtype=bool)
            mask[24+i:136-i,32+j:128-j] = True
            valid = np.ones_like(mask)
            valid[:12+j] = False
            image = np.random.default_rng(17+i*3+j).integers(0,256,(160,160,3),dtype=np.uint8)
            image[~valid] = 0
            Image.fromarray(image).save(folder/f'{sid}.png')
            Image.fromarray(valid.astype(np.uint8)*255).save(folder/f'{sid}_alpha.png')
            Image.fromarray(mask.astype(np.uint8)*255).save(folder/f'{sid}_mask.png')
            (folder/f'{sid}.txt').write_text(f'{(i+j)%4} .20 .15 .80 .15 .80 .85 .20 .85\n')
            targets[sid] = folder/f'{sid}_mask.png'
            rows.append(dict(sample_id=sid,class_id=str((i+j)%4),label=c['classes'][(i+j)%4],
                             source_file=f'artificial_source_{i}',event='Hurricane Ian',
                             image_path=f'{sid}.png',validity_path=f'{sid}_alpha.png',label_path=f'{sid}.txt',
                             supervised_polygon_pixel_count=str(int((mask&valid).sum()))))
        folds.append(dict(info={'fold_id':f'artificial_fold_{i}'},manifest=folder/'unused_manifest.csv',
                          train=rows[:2],val=rows[2:]))
    selected = range(5) if mode == 'all' else (range(3) if mode == 'parte1' else range(3,5))
    output = root / ('all' if mode=='all' else 'split')
    with exp.offline():
        for i in selected:
            # Perturb process-wide RNG deliberately; native initialization must reset it.
            random.random()
            np.random.random(17)
            torch.rand(17)
            fold = folds[i]
            split.train_fold(c,fold,targets,output/'scientific'/fold['info']['fold_id'],[],lambda epoch:None)
            split.verify_fold(c,fold,targets,output/'scientific'/fold['info']['fold_id'])
    exp.write_json(root/f'fixture_{mode}.json',dict(artificial_only=True,completed_folds=list(selected),
                   scientific_uav_runs=0,scientific_uav_forwards=0,final_event_reads=0))


class PlanTests(unittest.TestCase):
    def test_exact_original_five_rounds_in_order(self):
        p,c,out=split.load_plan()
        self.assertEqual([len(v) for v in p['parts'].values()],[3,2])
        self.assertEqual(c,exp.load_config())
        self.assertFalse(p['scientific_recipe_changed'])
        self.assertFalse(p['reuse_technical_checkpoint'])
        self.assertFalse(p['automatic_part2'])
        self.assertFalse(p['authorization']['assistant_scientific_execution'])
        self.assertNotEqual(out,exp.OUT)

    def test_missing_or_duplicate_round_is_rejected(self):
        p,_,_=split.load_plan()
        p['parts']['parte2'][1]=p['parts']['parte1'][0]
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'invalid.json'
            exp.write_json(file,p)
            with patch.object(split,'CONFIG',file),self.assertRaisesRegex(RuntimeError,'original five'):
                split.load_plan()

    def test_changed_scientific_recipe_pointer_is_rejected(self):
        p,_,_=split.load_plan()
        p['base_config_sha256']='0'*64
        with tempfile.TemporaryDirectory() as d:
            file=Path(d)/'invalid.json'
            exp.write_json(file,p)
            with patch.object(split,'CONFIG',file),self.assertRaisesRegex(RuntimeError,'scientific recipe'):
                split.load_plan()

    def test_part2_does_not_admit_before_part1_complete(self):
        p,_,_=split.load_plan()
        b=dict(parte2_authorized=True,parte2_consumed=False)
        with tempfile.TemporaryDirectory() as d,patch.object(split,'scope',return_value=({},b)):
            with self.assertRaisesRegex(RuntimeError,'Complete parte1'):
                split.admit(p,Path(d),'parte2')
            self.assertFalse(b['parte2_consumed'])

    def test_partial_session_cannot_retry(self):
        p,_,_=split.load_plan()
        b=dict(parte1_authorized=True,parte1_consumed=False)
        with tempfile.TemporaryDirectory() as d,patch.object(split,'scope',return_value=({},b)):
            out=Path(d)
            exp.write_json(out/'parte1_started.json',{})
            with self.assertRaisesRegex(RuntimeError,'partial retry'):
                split.admit(p,out,'parte1')

    def test_second_session_space_check_counts_only_remaining_two_rounds(self):
        p,_,_=split.load_plan()
        b=dict(parte2_authorized=True,parte2_consumed=False)
        with tempfile.TemporaryDirectory() as d,patch.object(split,'scope',return_value=({},b)), \
                patch.object(split.shutil,'disk_usage',return_value=SimpleNamespace(free=int(2.5*1024**3))):
            out=Path(d)
            exp.write_json(out/'parte1_complete.json',{})
            with patch.object(exp,'write_json') as write:
                split.admit(p,out,'parte2')
                self.assertEqual(write.call_count,2)
            self.assertTrue(b['parte2_consumed'])
            self.assertFalse(b['parte2_authorized'])

    def test_consumed_scope_cannot_repeat(self):
        p,_,_=split.load_plan()
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(split, 'scope', return_value=({}, dict(parte1_authorized=False, parte1_consumed=True))),
        ):
            with self.assertRaisesRegex(RuntimeError,'missing/consumed'):
                split.admit(p,Path(d),'parte1')

    def test_completed_session_is_read_only_on_repeat(self):
        p,c,_=split.load_plan()
        with tempfile.TemporaryDirectory() as d,patch.object(split,'verify_part') as verify, \
                patch.object(split,'admit') as admit,patch.object(split,'train_fold') as train:
            out=Path(d)
            exp.write_json(out/'parte1_complete.json',{})
            split.run_part(p,c,out,[],{},None,'parte1')
            verify.assert_called_once()
            admit.assert_not_called()
            train.assert_not_called()

    def test_changed_completed_round_rejected_before_second_part(self):
        p,c,_=split.load_plan()
        fid=p['parts']['parte1'][0]
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            exp.write_json(out/'registration.json',{})
            exp.write_json(out/'scientific'/fid/'fold_complete.json',{'changed':True})
            exp.write_json(out/'parte1_complete.json',dict(plan_sha256=exp.sha256(split.CONFIG),
                           registration_sha256=exp.sha256(out/'registration.json'),
                           folds={f:'0'*64 for f in p['parts']['parte1']}))
            with self.assertRaisesRegex(RuntimeError,'round receipt changed'):
                split.verify_part(p,c,out,[{'info':{'fold_id':fid}}],{},'parte1')

    def test_optimizer_digest_detects_moment_changes(self):
        a={'state':{0:{'step':torch.tensor(1.),'exp_avg':torch.ones(3)}}}
        b=deepcopy(a)
        b['state'][0]['exp_avg'][1]+=1
        self.assertNotEqual(split.digest_state(a),split.digest_state(b))

    def test_output_scope_restored_after_error(self):
        previous=exp.OUT
        with self.assertRaises(RuntimeError):
            with split.report_output(Path('/private/tmp/artificial_report')):
                raise RuntimeError('artificial')
        self.assertEqual(exp.OUT,previous)


class NativeProcessEquivalenceTests(unittest.TestCase):
    def test_five_native_rounds_match_exactly_across_three_fresh_processes(self):
        before=exp.sha256(exp.STATE)
        with tempfile.TemporaryDirectory(prefix='RTMDET_ARTIFICIAL_') as d:
            root=Path(d)
            exp.write_json(root/'artificial_only.json',{'artificial_only':True})
            environment=os.environ.copy()
            environment['PYTHONNOUSERSITE']='1'
            environment.pop('PYTHONPATH',None)
            environment.pop('PYTHONHOME',None)
            for mode in ('all','parte1','parte2'):
                with (root/f'{mode}.log').open('w') as log:
                    result=subprocess.run([sys.executable,'-m','tests.test_uav_rtmdet_split','--fixture',d,mode],
                                           cwd=exp.ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,timeout=600)
                self.assertEqual(result.returncode,0,(root/f'{mode}.log').read_text()[-6000:])
            summaries=[]
            records_a,records_b=[],[]
            for i in range(5):
                a=root/'all/scientific'/f'artificial_fold_{i}'
                b=root/'split/scientific'/f'artificial_fold_{i}'
                aa,bb=exp.read_json(a/'checkpoint_hash.json'),exp.read_json(b/'checkpoint_hash.json')
                for field in ('initial_model_sha256','model_sha256','optimizer_state_sha256'):
                    self.assertEqual(aa[field],bb[field],f'{i}/{field}')
                ha,hb=exp.read_json(a/'epoch_history.json'),exp.read_json(b/'epoch_history.json')
                self.assertEqual(len(ha),30)
                for x,y in zip(ha,hb):
                    self.assertEqual(x['model_sha256'],y['model_sha256'])
                    for phase in ('train','validation'):
                        self.assertEqual(x[phase]['loss'],y[phase]['loss'])
                        self.assertEqual(x[phase]['optimizer_steps'],y[phase]['optimizer_steps'])
                pa,pb=exp.read_json(a/'predictions.json'),exp.read_json(b/'predictions.json')
                self.assertEqual(pa,pb)
                records_a+=pa;records_b+=pb
                for file in (a/'masks').glob('*.npz'):
                    with np.load(file,allow_pickle=False) as x,np.load(b/'masks'/file.name,allow_pickle=False) as y:
                        for field in x.files:self.assertTrue(np.array_equal(x[field],y[field]),field)
                summaries.append(dict(fold=i,epochs_compared=30,model=aa['model_sha256'],
                                      optimizer=aa['optimizer_state_sha256'],predictions_equal=True,masks_equal=True))
            metrics=exp.common.grouped_metrics(records_a,exp.load_config())
            self.assertEqual(metrics,exp.common.grouped_metrics(records_b,exp.load_config()))
            evidence=exp.OUT.parent/'split_equivalence_20261020.json'
            exp.write_json(
                evidence,
                dict(
                    status='PASS_EXACT_ARTIFICIAL_PROCESS_EQUIVALENCE',
                    processes=3,
                    reference_rounds=5,
                    split_rounds=[3, 2],
                    epochs_per_round=30,
                    model_epoch_hashes_compared=150,
                    optimizer_states_compared=5,
                    prediction_records_and_masks_exact=True,
                    all_grouped_metrics_exact=True,
                    scientific_uav_runs=0,
                    scientific_uav_forwards=0,
                    final_event_reads=0,
                    limitations='Artificial data in the current pinned CPU environment; full UAV runs not duplicated',
                    source_pins=split.source_pins(),
                    folds=summaries,
                ),
            )
        self.assertEqual(exp.sha256(exp.STATE),before,'Artificial equivalence must not change execution gates')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--fixture':
        artificial_fixture(sys.argv[2],sys.argv[3])
    else:
        unittest.main()
