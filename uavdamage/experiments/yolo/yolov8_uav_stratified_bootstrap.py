"""Fixed proportional TRAIN bootstraps, with exact class/source counts.

Index-only implementation. One protected group per row is required by this
registered dataset; refuse a later multi-view/group dataset instead of silently
sampling its views independently. No validation data or image pixels are used.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

from uavdamage.experiments.yolo.yolov8_uav_repeat_factor_sampling import (
    CLASSES, build_index_loader as build_index_loader, planned_budget, require, sequence_hash,
)

VERSION = "Y8-UAV-STRATIFIED-BOOTSTRAP-v1"
MEMBER_SEEDS = (17, 29, 43)


@dataclass(frozen=True)
class BootstrapSchedule:
    sample_ids: tuple[str, ...]
    bag: tuple[str, ...]
    epochs: tuple[tuple[str, ...], ...]
    member_seed: int
    held_out_source: str
    stratum_counts: tuple[tuple[str, str, int], ...]


def validate_rows(rows, held_out_source):
    require(bool(rows) and bool(held_out_source), "TRAIN population and held-out source required")
    require("laura" not in held_out_source.lower(), "Final event cannot be a development fold")
    require(all(r["future_split"] == "TRAIN" for r in rows), "Only TRAIN may enter bootstrap")
    require(all(r["source_file"] and r["source_file"] != held_out_source for r in rows), "Held-out source in bootstrap")
    require(all("laura" not in (r["source_file"] + r["event"]).lower() for r in rows), "Final event in bootstrap")
    require(len({r["sample_id"] for r in rows}) == len(rows), "Duplicate sample identity")
    for key in ("building_group_id", "split_group_id"):
        require(all(r[key] for r in rows) and len({r[key] for r in rows}) == len(rows),
                f"Expected one protected unit per row; regroup dataset before sampling: {key}")
    require({r["label"] for r in rows} == set(CLASSES), "All four training classes required")
    require(all(str(r["class_id"]) == str(CLASSES.index(r["label"])) for r in rows), "Class ID/order mismatch")


def build_schedule(rows, held_out_source, *, seed=17, epochs=30):
    require(type(seed) is int and seed >= 0, "Nonnegative integer seed required")
    require(type(epochs) is int and epochs > 0, "Positive integer epoch budget required")
    validate_rows(rows, held_out_source)
    strata = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        strata[row["source_file"], row["label"]].append(row["sample_id"])
    # Separate bootstrap membership and ordering RNGs from one another and from
    # the framework's training RNG. The bag is sampled ONCE, not every epoch.
    bag_rng = random.Random(seed)
    bag = tuple(sid for key, ids in sorted(strata.items()) for sid in bag_rng.choices(ids, k=len(ids)))
    frozen_counts = Counter(bag)
    order_seed = int.from_bytes(hashlib.sha256(f"{VERSION}|order|{seed}".encode()).digest(), "big")
    order_rng = random.Random(order_seed)
    schedules = []
    for _ in range(epochs):
        order = list(bag)
        order_rng.shuffle(order)
        require(Counter(order) == frozen_counts, "Fixed bootstrap multiplicities changed")
        schedules.append(tuple(order))
    return BootstrapSchedule(tuple(sorted(r["sample_id"] for r in rows)), bag, tuple(schedules), seed,
                             held_out_source, tuple((s, c, len(ids)) for (s, c), ids in sorted(strata.items())))


def summarize(schedule, rows):
    by_id = {r["sample_id"]: r for r in rows}
    counts = Counter(schedule.bag)
    actual = Counter((by_id[sid]["source_file"], by_id[sid]["label"]) for sid in schedule.bag)
    expected = {(s, c): n for s, c, n in schedule.stratum_counts}
    require(actual == expected, "Proportional source/class counts changed")
    require(all(Counter(epoch) == counts for epoch in schedule.epochs), "Bag changed across epochs")
    by_class = {}
    for label in CLASSES:
        ids = {r["sample_id"] for r in rows if r["label"] == label}
        by_class[label] = {"original_count": len(ids), "draws_per_epoch": sum(counts[s] for s in ids),
                           "unique_in_bag": len(ids & counts.keys()),
                           "unique_fraction": len(ids & counts.keys()) / len(ids)}
    return {"version": VERSION, "member_seed": schedule.member_seed,
            "training_units": len(schedule.sample_ids), "draws_per_epoch": len(schedule.bag),
            "epochs": len(schedule.epochs), "unique_in_bag": len(counts),
            "unique_fraction": len(counts)/len(schedule.sample_ids),
            "out_of_bag_count": len(schedule.sample_ids)-len(counts),
            "maximum_multiplicity": max(counts.values()), "all_strata_exact": True,
            "membership_fixed_across_epochs": True, "by_class": by_class,
            "strata": [{"source": s, "class": c, "original_count": n, "bag_draws": actual[s, c]}
                       for s, c, n in schedule.stratum_counts],
            "bag_sha256": sequence_hash(schedule.bag),
            "stream_sha256": sequence_hash(s for e in schedule.epochs for s in e),
            "budget": planned_budget(len(schedule.bag), epochs=len(schedule.epochs))}


def preparation_gate(config):
    require(config["experiment_id"] == "Y8-UAV-STRATIFIED-BOOTSTRAP", "Candidate mismatch")
    require(config["status"] == "PREPARATION_ONLY", "Preparation-only entry point")
    require(config["authorization"]["preparation_authorized"] is True, "Preparation authorization missing")
    require(all(v is False for k, v in config["authorization"].items() if k != "preparation_authorized"),
            "Scientific execution must not be authorized by a preparation config")
    require(config["sampling"]["protocol_version"] == VERSION, "Sampling protocol changed")
    require(config["sampling"]["strata"] == ["source_file", "label"], "Strata changed")
    require(config["sampling"]["members"] == list(MEMBER_SEEDS), "Proposed member bank changed")
    require(config["sampling"]["multiplicity"] == "fixed_once_per_member_for_all_epochs", "Bootstrap must be fixed")
    require(config["sampling"]["draws_per_stratum"] == "original_TRAIN_stratum_count", "Proportions changed")
    require(config["sampling"]["replacement"] is True, "Bootstrap replacement required")
    require(config["training"]["epochs"] == 30 and config["training"]["imgsz"] == 160, "Frozen budget changed")
    require(config["comparison"]["selected_scope"] is None and config["comparison"]["new_runs_authorized"] == 0,
            "Scope/execution selection belongs in a separate registration")
    require(config["decision_rule"]["primary_metric"] is None
            and config["decision_rule"]["macro_f1_aggregation"] is None,
            "Historical metric questions must not be resolved by preparation")
