import json
from pathlib import Path

from uavdamage.experiments.yolo.phase11 import audit_yolov8_uav_phase11_p06_combo_m10_r160 as audit
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p06_combo_m10_r160_scientific as scientific


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m10_r160.json"
M125_CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_combo_m125_r160.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_parallel_candidate_is_distinct_and_exactly_frozen():
    candidate = load(CONFIG)
    current = load(M125_CONFIG)
    assert candidate["candidate_id"] == "Y8-UAV-COMBO-M10-R160"
    assert current["candidate_id"] == "Y8-UAV-COMBO-M125-R160"
    assert candidate["variant"]["context_margin_fraction"] == 0.1
    assert current["variant"]["context_margin_fraction"] == 0.125
    assert candidate["variant"]["input_size"] == current["variant"]["input_size"] == 160
    assert candidate["dataset"]["output_root"] != current["dataset"]["output_root"]
    assert candidate["authorization"]["parallel_execution_authorized"] is True
    assert candidate["scientific_seeds"] == [17, 29, 43]
    assert candidate["decision_rule"]["keep_allowed"] is False
    assert candidate["final_event_must_remain_sealed"] is True


def test_materialized_candidate_and_evaluation_targets_are_registered():
    candidate = load(CONFIG)
    assert candidate["dataset"]["materialized"] is True
    assert len(candidate["dataset"]["expected_dataset_sha256"]) == 64
    assert len(candidate["dataset"]["expected_materialized_manifest_sha256"]) == 64
    assert len(candidate["dataset"]["expected_evaluation_target_sha256"]) == 64
    target = audit.evaluation_target_audit(candidate)
    assert target["status"] == "PASS"
    assert target["mask_count"] == 972


def test_training_config_is_portable_and_changes_no_training_controls():
    candidate = load(CONFIG)
    run = audit.build_training_config(candidate, seed=17, epochs=30)
    audit.validate_training_config(candidate, run, seed=17, epochs=30)
    runtime_yaml = ROOT / run["dataset_yaml"]
    assert runtime_yaml.name == "dataset.runtime.yaml"
    assert runtime_yaml.is_file()
    assert run["training"]["imgsz"] == 160
    assert run["training"]["augmentation"] and all(
        float(value) == 0.0 for value in run["training"]["augmentation"].values()
    )


def test_scientific_config_uses_frozen_targets_and_separate_output():
    candidate = load(CONFIG)
    run = scientific.build_run_config(candidate, seed=29)
    target = run["evaluation"]["target_rasterization"]
    assert run["run_id"] == "Y8-UAV-COMBO-M10-R160__margin_10_resolution_160__seed29"
    assert "Y8-UAV-COMBO-M125-R160" not in run["output_root"]
    assert target["reference_root"] == candidate["dataset"]["evaluation_target_root"]
    assert (
        target["required_combined_mask_sha256"]
        == candidate["dataset"]["expected_evaluation_target_sha256"]
    )
