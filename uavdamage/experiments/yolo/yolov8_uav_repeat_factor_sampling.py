"""Coverage-preserving class repeats with the previous fixed training budget.

Preparation and index-only loader validation require no model or image reads.
A repeat cycle is deliberately distinct from a fixed-budget trainer epoch.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

CLASSES = ("no damage", "minor damage", "major damage", "destroyed")
VERSION = "Y8-UAV-ORTHO-RFS-v1"


def validate_preparation_config(config):
    """Verify the fixed sampling recipe and limits before preparing a fold."""
    require(config['protocol_version'] == VERSION, 'Proposal protocol changed')
    require(config['experiment_id'] == 'Y8-UAV-ORTHO-RFS-S17', 'Candidate changed')
    require(config['status'] == 'PREPARATION_ONLY', 'Only preparation is supported')
    require(config['authorization']['preparation_authorized'] is True, 'Preparation not authorized')
    require(not any(v for k, v in config['authorization'].items() if k != 'preparation_authorized'),
            'This program is preparation-only')
    sampling = config['sampling']
    require(sampling['seed'] == 17, 'Only the proposed seed 17 is prepared')
    require(sampling['class_repeat_factor'] == 'sqrt(max_training_class_count / training_class_count)',
            'Repeat-factor formula changed')
    require(sampling['rfs_frequency_threshold'] == 'max(training_class_frequency)', 'RFS threshold changed')
    require(sampling['target_class_exposure'] == 'sqrt(training_class_count) / sum(sqrt(training_class_count))',
            'Target exposure changed')
    require(sampling['target_matches_previous_tempered_resampling'] is True, 'Class exposure must be preserved')
    require(sampling['rounding'] == 'independent per-building floor plus Bernoulli fractional part, each cycle',
            'Rounding changed')
    require(sampling['shuffle'] == 'uniform random permutation of the complete repeated cycle', 'Shuffle changed')
    require(sampling['implementation'] == 'Python random.Random(17), sorted sample IDs before each draw cycle',
            'Random implementation changed')
    require(sampling['cycle_boundary'] == 'carry unfinished cycle across fixed N-presentation trainer epochs',
            'Cycle boundary changed')
    require(sampling['budget'] == 'exactly 30 * N presentations; final cycle may be partially consumed',
            'Draw budget changed')
    require(not sampling['search_or_parameter_sweep'] and not sampling['source_or_error_based_weights']
            and not sampling['new_augmentation'], 'Unregistered secondary treatment')


def require(condition, message):
    """Raise an error with the supplied message when a sampling invariant fails."""
    if not condition:
        raise ValueError(message)


def sequence_hash(values):
    """Return an order-sensitive digest of the supplied sample sequence."""
    h = hashlib.sha256()
    for value in values:
        h.update((str(value) + "\n").encode())
    return h.hexdigest()


def validate_training_rows(rows, held_out_source):
    """Reject held-out rows and return the training count for each damage class."""
    require(bool(rows), "Empty training population")
    require(bool(held_out_source), "Held-out source required")
    require(all(r["future_split"] == "TRAIN" for r in rows), "Non-TRAIN row in sampler")
    require(all(r["source_file"] != held_out_source for r in rows), "Held-out source in sampler")
    require(all("laura" not in str(r.get("event", "")).lower()
                and "laura" not in r["source_file"].lower() for r in rows), "Final event in sampler")
    require(len({r["sample_id"] for r in rows}) == len(rows), "Duplicate sample identity")
    counts = Counter(r["label"] for r in rows)
    require(set(counts) == set(CLASSES), "All four TRAIN classes must be present")
    return {c: counts[c] for c in CLASSES}


def repeat_factors(counts):
    """RFS threshold=max TRAIN class frequency: same target exposure as 1/sqrt(n)."""
    require(set(counts) == set(CLASSES), "Class names changed")
    require(all(type(v) is int and v > 0 for v in counts.values()), "Invalid class count")
    largest = max(counts.values())
    return {c: math.sqrt(largest / counts[c]) for c in CLASSES}


@dataclass
class Schedule:
    sample_ids: tuple[str, ...]
    epochs: list[tuple[str, ...]]
    cycles: list[dict]
    counts: dict[str, int]
    factors: dict[str, float]


def build_schedule(rows, held_out_source, *, seed=17, epochs=30):
    """Return a seeded draw schedule partitioned into equal training budgets."""
    require(type(seed) is int and seed >= 0, "Invalid seed")
    require(type(epochs) is int and epochs > 0, "Invalid epoch budget")
    counts = validate_training_rows(rows, held_out_source)
    factors = repeat_factors(counts)
    ordered = sorted(rows, key=lambda r: r["sample_id"])
    ids = tuple(r["sample_id"] for r in ordered)
    rng = random.Random(seed)
    budget = len(ids) * epochs
    stream, cycles = [], []
    while len(stream) < budget:
        cycle = []
        for row in ordered:
            factor = factors[row["label"]]
            whole = math.floor(factor)
            repeats = whole + int(rng.random() < factor - whole)
            cycle.extend([row["sample_id"]] * repeats)
        rng.shuffle(cycle)
        frequencies = Counter(cycle)
        require(set(frequencies) == set(ids), "Cycle lost a training identity")
        for row in ordered:
            require(math.floor(factors[row['label']]) <= frequencies[row['sample_id']]
                    <= math.ceil(factors[row['label']]), "Repeat count outside rounding bounds")
        consumed = min(len(cycle), budget - len(stream))
        cycles.append({"cycle": len(cycles) + 1, "start_draw": len(stream),
                       "full_length": len(cycle), "consumed_length": consumed,
                       "complete": consumed == len(cycle),
                       "full_cycle_unique": len(frequencies),
                       "consumed_unique": len(set(cycle[:consumed])),
                       "max_repeats_in_full_cycle": max(frequencies.values()),
                       "full_cycle_sha256": sequence_hash(cycle)})
        stream.extend(cycle[:consumed])
    require(len(stream) == budget, "Training budget changed")
    return Schedule(ids, [tuple(stream[i:i+len(ids)]) for i in range(0, budget, len(ids))],
                    cycles, counts, factors)


def summarize_schedule(schedule, rows):
    """Report exposure and repetition statistics for the scheduled training rows."""
    by_id = {r['sample_id']: r for r in rows}
    n = len(schedule.sample_ids)
    counts = Counter(chain.from_iterable(schedule.epochs))
    draws = sum(counts.values())
    by_class = Counter()
    source_class = Counter()
    for sid, count in counts.items():
        row = by_id[sid]
        by_class[row['label']] += count
        source_class[row['source_file'], row['label']] += count
    expected_length = sum(schedule.counts[c] * schedule.factors[c] for c in CLASSES)
    target = {c: schedule.counts[c] * schedule.factors[c] / expected_length for c in CLASSES}
    unique_by_epoch = [len(set(e)) for e in schedule.epochs]
    per_class = {}
    for c in CLASSES:
        class_ids = {r['sample_id'] for r in rows if r['label'] == c}
        repeats = [counts[s] for s in class_ids]
        per_class[c] = {'training_buildings': len(class_ids), 'target_exposure': target[c],
                        'realized_exposure': by_class[c] / draws, 'draws': by_class[c],
                        'min_presentations_per_building': min(repeats),
                        'max_presentations_per_building': max(repeats),
                        'mean_unique_fraction_per_budget_epoch':
                            sum(len(set(e) & class_ids) / len(class_ids) for e in schedule.epochs)
                            / len(schedule.epochs)}
    full_cycles = [c for c in schedule.cycles if c['complete']]
    return {'training_buildings': n, 'total_draws': draws, 'budget_epochs': len(schedule.epochs),
            'expected_cycle_length': expected_length, 'expected_cycle_expansion': expected_length / n,
            'repeat_factors': schedule.factors, 'expected_class_exposure': target,
            'realized_class_exposure': {c: by_class[c] / draws for c in CLASSES},
            'complete_cycles': len(full_cycles), 'last_cycle': schedule.cycles[-1],
            'full_cycle_coverage_fraction': 1.0,
            'mean_unique_fraction_per_budget_epoch': sum(unique_by_epoch) / len(unique_by_epoch) / n,
            'unique_per_budget_epoch': unique_by_epoch,
            'cumulative_unique': len(counts), 'cumulative_coverage_fraction': len(counts) / n,
            'maximum_repeats_in_full_cycle': max(c['max_repeats_in_full_cycle'] for c in schedule.cycles),
            'minimum_presentations_per_building': min(counts.values()),
            'maximum_presentations_per_building': max(counts.values()),
            'sequence_sha256': sequence_hash(chain.from_iterable(schedule.epochs)),
            'by_class': per_class,
            'source_class_draws': [{'source': s, 'class': c, 'draws': v}
                                   for (s, c), v in sorted(source_class.items())]}


class EpochBudgetSampler:
    """Replay one exact N-draw slice per loader epoch, carrying cycles across it.

    Every new training run needs a fresh instance. Auditing must use a separate
    loader. Mid-epoch resets and consuming beyond the frozen budget fail closed.
    """
    def __init__(self, schedule, dataset_sample_ids):
        ids = tuple(dataset_sample_ids)
        require(len(set(ids)) == len(ids), "Duplicate dataset identity")
        require(set(ids) == set(schedule.sample_ids), "Dataset population differs from schedule")
        self.schedule = schedule
        self.index = {sid: i for i, sid in enumerate(ids)}
        self.next_epoch = 0
        self.active = False

    def __len__(self):
        return len(self.schedule.sample_ids)

    def __iter__(self):
        require(not self.active, "Sampler restarted before epoch completion")
        require(self.next_epoch < len(self.schedule.epochs), "Frozen training budget exhausted")
        self.active = True
        epoch = self.schedule.epochs[self.next_epoch]
        self.next_epoch += 1
        for sid in epoch:
            yield self.index[sid]
        self.active = False


def build_index_loader(schedule, dataset):
    """Pinned real Ultralytics loader, also usable with an index-only dataset."""
    import torch
    from ultralytics.data.build import InfiniteDataLoader, seed_worker

    ids = [Path(p).stem for p in dataset.im_files]
    sampler = EpochBudgetSampler(schedule, ids)
    return InfiniteDataLoader(dataset=dataset, batch_size=16, shuffle=False,
                              sampler=sampler, num_workers=0, pin_memory=False,
                              collate_fn=dataset.collate_fn, worker_init_fn=seed_worker,
                              generator=torch.Generator().manual_seed(6148914691236517204),
                              drop_last=False)


def planned_budget(n, *, epochs=30, batch=16, nbs=64, warmup_epochs=3.0):
    """Reproduce the pinned trainer's step indices without creating a model."""
    require(type(n) is int and n > 0, "Invalid training population")
    require(epochs > 0 and batch > 0 and nbs >= batch, "Invalid budget")
    batches = math.ceil(n / batch)
    warmup = round(min(warmup_epochs, max(epochs - 1, 0)) * batches)
    accumulation = max(round(nbs / batch), 1)
    last_step = -1
    optimizer_indices = []
    for index in range(epochs * batches):
        if index < warmup:
            accumulation = max(1, round(1 + (nbs / batch - 1) * index / warmup))
        if index - last_step >= accumulation:
            optimizer_indices.append(index)
            last_step = index
    return {'draws_per_budget_epoch': n, 'budget_epochs': epochs,
            'total_presentations': n * epochs, 'batches_per_epoch': batches,
            'total_batches': batches * epochs, 'last_batch_size': n % batch or batch,
            'warmup_batches': warmup, 'planned_optimizer_updates': len(optimizer_indices),
            'optimizer_step_indices_sha256': sequence_hash(optimizer_indices),
            'optimizer_auto_iterations': math.ceil(n / max(batch, nbs)) * epochs,
            'actual_optimizer_steps_observed': False}
