import math
import json
import unittest
from copy import deepcopy
from itertools import chain
from pathlib import Path

from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import (
    CLASSES, EpochBudgetSampler, build_schedule, planned_budget,
    repeat_factors, sequence_hash, summarize_schedule, validate_preparation_config,
)


def rows(counts=(16, 9, 4, 1)):
    return [{'sample_id': f'{c}-{i:03d}', 'label': c, 'future_split': 'TRAIN',
             'source_file': 'training.tif', 'event': 'development'}
            for c, n in zip(CLASSES, counts) for i in range(n)]


class RepeatFactorSamplingTests(unittest.TestCase):
    def test_preparation_rejects_training_authorization_and_formula_drift(self):
        config = json.loads(Path('configs/yolov8_uav_orthomosaic_repeat_factor_seed17.json').read_text())
        validate_preparation_config(config)
        changed = deepcopy(config)
        changed['authorization']['scientific_training_authorized'] = True
        with self.assertRaisesRegex(ValueError, 'preparation-only'):
            validate_preparation_config(changed)
        changed = deepcopy(config)
        changed['sampling']['seed'] = 29
        with self.assertRaisesRegex(ValueError, 'seed 17'):
            validate_preparation_config(changed)
        changed = deepcopy(config)
        changed['sampling']['class_repeat_factor'] = 'inverse frequency'
        with self.assertRaisesRegex(ValueError, 'formula changed'):
            validate_preparation_config(changed)

    def test_expected_exposure_matches_old_tempered_distribution(self):
        data = rows()
        schedule = build_schedule(data, 'held-out.tif')
        total = sum(math.sqrt(n) for n in schedule.counts.values())
        result = summarize_schedule(schedule, data)
        for c, count in schedule.counts.items():
            self.assertAlmostEqual(result['expected_class_exposure'][c], math.sqrt(count) / total)
        self.assertEqual(schedule.factors['no damage'], 1)

    def test_complete_cycles_cover_all_rows_with_bounded_repetitions(self):
        schedule = build_schedule(rows(), 'held-out.tif', epochs=5)
        flat = list(chain.from_iterable(schedule.epochs))
        for cycle in schedule.cycles:
            self.assertEqual(cycle['full_cycle_unique'], 30)
            self.assertLessEqual(cycle['max_repeats_in_full_cycle'], 4)
            if cycle['complete']:
                actual = flat[cycle['start_draw']:cycle['start_draw']+cycle['full_length']]
                self.assertEqual(set(actual), set(schedule.sample_ids))
                self.assertEqual(sequence_hash(actual), cycle['full_cycle_sha256'])

    def test_epoch_boundary_does_not_discard_cycle_tail(self):
        schedule = build_schedule(rows(), 'held-out.tif', epochs=5)
        first = schedule.cycles[0]
        self.assertGreater(first['full_length'], len(schedule.sample_ids))
        flat = list(chain.from_iterable(schedule.epochs))
        self.assertEqual(sequence_hash(flat[:first['full_length']]), first['full_cycle_sha256'])
        self.assertEqual([len(e) for e in schedule.epochs], [30] * 5)
        self.assertEqual(sum(c['consumed_length'] for c in schedule.cycles), 150)

    def test_finite_budget_cuts_only_final_cycle(self):
        schedule = build_schedule(rows(), 'held-out.tif', epochs=1)
        self.assertEqual(sum(map(len, schedule.epochs)), 30)
        self.assertFalse(schedule.cycles[-1]['complete'])
        self.assertLess(schedule.cycles[-1]['consumed_length'], schedule.cycles[-1]['full_length'])

    def test_equal_classes_reduce_to_full_permutations(self):
        schedule = build_schedule(rows((3, 3, 3, 3)), 'held-out.tif', epochs=3)
        self.assertEqual(set(schedule.factors.values()), {1.0})
        for epoch in schedule.epochs:
            self.assertEqual(len(epoch), len(set(epoch)))
            self.assertEqual(set(epoch), set(schedule.sample_ids))

    def test_schedule_deterministic_independent_of_manifest_order(self):
        data = rows()
        a = build_schedule(data, 'held-out.tif', epochs=3)
        b = build_schedule(list(reversed(data)), 'held-out.tif', epochs=3)
        self.assertEqual(a, b)

    def test_actual_dataset_order_is_mapped_by_identity(self):
        schedule = build_schedule(rows(), 'held-out.tif', epochs=2)
        ids = tuple(reversed(schedule.sample_ids))
        sampler = EpochBudgetSampler(schedule, ids)
        for expected in schedule.epochs:
            self.assertEqual(tuple(ids[i] for i in sampler), expected)
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            list(sampler)

    def test_mid_epoch_reset_cannot_silently_skip_data(self):
        schedule = build_schedule(rows(), 'held-out.tif', epochs=2)
        sampler = EpochBudgetSampler(schedule, schedule.sample_ids)
        current = iter(sampler)
        next(current)
        with self.assertRaisesRegex(ValueError, 'before epoch completion'):
            next(iter(sampler))

    def test_validation_and_heldout_rows_cannot_enter_sampler(self):
        for mutation, expected in [({'future_split': 'VALIDATION'}, 'Non-TRAIN'),
                                   ({'source_file': 'held-out.tif'}, 'Held-out'),
                                   ({'event': 'Hurricane Laura'}, 'Final event')]:
            data = rows()
            data[0].update(mutation)
            with self.assertRaisesRegex(ValueError, expected):
                build_schedule(data, 'held-out.tif')

    def test_missing_classes_duplicate_ids_and_wrong_dataset_fail(self):
        with self.assertRaisesRegex(ValueError, 'four TRAIN classes'):
            build_schedule(rows((3, 3, 3, 0)), 'held-out.tif')
        data = rows()
        data[1]['sample_id'] = data[0]['sample_id']
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            build_schedule(data, 'held-out.tif')
        schedule = build_schedule(rows(), 'held-out.tif')
        with self.assertRaisesRegex(ValueError, 'population differs'):
            EpochBudgetSampler(schedule, schedule.sample_ids[:-1])
        with self.assertRaisesRegex(ValueError, 'Invalid class count'):
            repeat_factors(dict(zip(CLASSES, (3, 2, 1, 0))))

    def test_budget_retains_partial_batches_without_extra_presentations(self):
        budget = planned_budget(31, epochs=30)
        self.assertEqual(budget['total_presentations'], 930)
        self.assertEqual(budget['total_batches'], 60)
        self.assertEqual(budget['last_batch_size'], 15)
        self.assertEqual(budget['warmup_batches'], 6)
        self.assertFalse(budget['actual_optimizer_steps_observed'])


if __name__ == '__main__':
    unittest.main()
