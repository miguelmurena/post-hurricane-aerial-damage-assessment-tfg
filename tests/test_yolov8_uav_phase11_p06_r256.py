import json
from pathlib import Path

from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p06_r256_later_seeds as later
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p06_r256_scientific as scientific
from uavdamage.experiments.yolo.phase11 import run_yolov8_uav_phase11_p06_r256_timing as timing


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/yolov8_uav_phase11_p06_r256.json"
STATE = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"


def load_candidate():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_r256_is_resolution_only_with_all_three_scientific_seeds_complete():
    candidate = load_candidate()
    assert candidate["candidate_id"] == "Y8-UAV-P06-R256"
    assert candidate["dataset_variant_id"] == "Y8-UAV-R256"
    assert candidate["control"] == "Y8-UAV-B00"
    assert candidate["variant"]["input_size"] == 256
    assert candidate["variant"]["context_margin_fraction"] == 0.0
    assert candidate["variant"]["geometry"] == "original_polygon_0pct"
    assert candidate["timing_epoch_authorized"] is True
    assert candidate["allowed_timing_epochs"] == 1
    assert candidate["timing_epoch_completed"] is True
    assert candidate["timing_authorization_consumed"] is True
    assert candidate["scientific_training_authorized"] is True
    assert candidate["scientific_authorization_consumed"] is True
    assert candidate["scientific_training_completed"] is True
    assert candidate["completed_scientific_seeds"] == [17, 29, 43]
    assert candidate["allowed_scientific_epochs"] == 30
    assert candidate["allowed_scientific_seed"] == 17
    assert candidate["unauthorized_scientific_seeds"] == [59, 71]
    assert candidate["scientific_authorization"]["repeat_authorized"] is False
    assert candidate["scientific_authorization"]["other_candidate_authorized"] is False
    assert candidate["candidate_metrics_may_be_viewed"] is False
    assert candidate["scientific_candidate_metrics_may_be_viewed"] is True


def test_r256_materialized_fingerprints_are_frozen():
    candidate = load_candidate()
    dataset = candidate["dataset"]
    assert len(dataset["expected_dataset_sha256"]) == 64
    assert len(dataset["expected_materialized_manifest_sha256"]) == 64
    assert len(dataset["expected_effective_assignment_sha256"]) == 64
    summary = json.loads((ROOT / dataset["dataset_summary"]).read_text(encoding="utf-8"))
    assert summary["status"] == "PASS"
    assert summary["variant"]["variant_id"] == "Y8-UAV-R256"
    assert summary["variant"]["input_size"] == 256
    assert summary["variant"]["context_margin_fraction"] == 0.0
    assert summary["core_dataset_fingerprint_sha256"] == dataset["expected_dataset_sha256"]
    assert summary["materialized_manifest_sha256"] == dataset["expected_materialized_manifest_sha256"]


def test_completed_timing_config_remains_exactly_one_epoch():
    candidate = load_candidate()
    run = timing.build_timing_config(candidate)
    assert run["training"]["imgsz"] == 256
    assert run["training"]["epochs"] == 1
    assert run["training"]["seed"] == 17
    assert run["training"]["batch"] == 16
    assert run["training"]["workers"] == 0
    assert run["training"]["amp"] is False
    assert timing.shared.training_uses_zero_augmentation(run)
    assert run["phase11_candidate"]["scientific_training_authorized"] is False
    assert run["phase11_candidate"]["parallel_m10_r160_job_untouched"] is True


def test_scientific_config_preserves_controls_and_exact_authorization():
    candidate = load_candidate()
    run = scientific.build_run_config(candidate)
    assert run["experiment_id"] == "Y8-UAV-P06-R256"
    assert run["run_id"] == "Y8-UAV-P06-R256__resolution_256__seed17"
    assert run["training"]["imgsz"] == 256
    assert run["training"]["epochs"] == 30
    assert run["training"]["seed"] == 17
    assert run["training"]["batch"] == 16
    assert run["training"]["workers"] == 0
    assert run["training"]["amp"] is False
    assert scientific.shared.training_uses_zero_augmentation(run)
    assert run["phase11_screen"]["primary_control"] == "Y8-UAV-B00"
    assert run["phase11_screen"]["secondary_control"] == "Y8-UAV-R160"
    assert run["phase11_screen"]["seeds_29_and_43_authorized"] is False
    assert run["phase11_screen"]["repeat_authorized"] is False


def test_sanitized_control_metrics_use_nested_report_schema():
    b00_summary = json.loads(scientific.B00_SUMMARY.read_text(encoding="utf-8"))
    r160_summary = json.loads(scientific.R160_SUMMARY.read_text(encoding="utf-8"))
    b00 = scientific.sanitized_metrics(b00_summary)
    r160 = scientific.sanitized_metrics(r160_summary)
    assert len(b00["source_macro_f1"]) == 5
    assert len(r160["source_macro_f1"]) == 5
    assert abs(b00["equal_source_macro_f1"] - 0.5040771902157655) < 1e-12
    assert scientific.metric_deltas(b00, b00)["equal_source_macro_f1"] == 0.0


def test_later_seed_authorizations_are_consumed_complete_and_nonrepeatable():
    candidate = load_candidate()
    authorization = candidate["later_seed_authorization"]
    assert authorization["required_order"] == [29, 43]
    assert authorization["projection_minutes_per_run"] == 192.7345
    assert authorization["projected_total_minutes"] == 385.469
    assert authorization["seed_29"]["authorized"] is True
    assert authorization["seed_29"]["authorization_consumed"] is True
    assert authorization["seed_29"]["completed"] is True
    assert authorization["seed_43"]["authorized"] is True
    assert authorization["seed_43"]["authorization_consumed"] is True
    assert authorization["seed_43"]["completed"] is True
    assert authorization["seed_43"]["blocked_until_seed_29_complete"] is False
    assert authorization["repeat_authorized"] is False
    assert authorization["other_candidate_authorized"] is False
    assert authorization["finalist_seeds_59_and_71_authorized"] is False


def test_three_seed_aggregate_is_complete_but_cannot_keep():
    candidate = load_candidate()
    seed43 = candidate["later_seed_results"]["43"]
    aggregate = seed43["three_seed_comparison"]
    assert seed43["status"] == "PASS"
    assert seed43["all_scientific_checks_pass"] is True
    assert aggregate["status"] == "PASS"
    assert aggregate["seeds"] == [17, 29, 43]
    assert aggregate["decision_against_registered_b00_control"] == (
        "NEEDS FULL DATA — STRONG IMPROVEMENT ELIGIBLE FOR FIVE-SEED CONFIRMATION"
    )
    assert aggregate["comparison_to_b00"]["paired_seed_wins"] == 3
    assert aggregate["comparison_to_b00"]["mean_nonnegative_source_count"] == 5
    assert aggregate["comparison_to_r160"]["paired_seed_wins"] == 2
    assert aggregate["keep_allowed"] is False
    assert aggregate["five_seed_confirmation_completed"] is False
    assert aggregate["final_event"]["references"] == 0
    assert aggregate["final_event"]["source_reads"] == 0
    assert aggregate["parallel_m10_r160_job_touched"] is False


def test_owner_closure_selects_r160_without_claiming_keep():
    candidate = load_candidate()
    closure = candidate["owner_closure"]
    assert candidate["status"] == "CLOSED_BY_OWNER_DO_NOT_SELECT_R256_RETAIN_R160"
    assert candidate["review_closed"] is True
    assert closure["status"] == "CLOSED_BY_OWNER"
    assert closure["selected_run_id"] == "Y8-UAV-R160"
    assert closure["selected_resolution"] == 160
    assert closure["keep_allowed"] is False
    assert closure["five_seed_confirmation_completed"] is False
    assert closure["seeds_59_and_71_authorized"] is False
    assert closure["parallel_m10_r160_job_touched"] is False


def test_local_workflow_records_resolution_closure_and_external_combo_boundary():
    state = json.loads(STATE.read_text(encoding="utf-8"))
    assert state["current_candidate"]["logical_id"] == "Y8-UAV-P06-R256"
    assert state["current_candidate"]["review_closed"] is True
    assert state["next_candidate_locked_until_current_closure"] is False
    assert state["next_candidate_preparation_authorized"] is False
    assert state["family_p06_row_inventory"]["Y8-UAV-R160"].startswith(
        "CLOSED_SELECTED_PROVISIONAL_P06_RESOLUTION"
    )
    assert state["family_p06_row_inventory"]["Y8-UAV-P06-R256"].startswith(
        "CLOSED_BY_OWNER"
    )
    assert state["parallel_external_candidate"]["logical_id"] == "Y8-UAV-COMBO-M10-R160"
    assert state["parallel_external_candidate"]["reported_external_status"] == (
        "RUNNING_ON_SEPARATE_APPLE_M2_PER_MIGUEL_2026_08_16"
    )


def test_later_seed_run_configs_change_only_the_seed():
    candidate = load_candidate()
    run29 = later.build_run_config(candidate, seed=29)
    run43 = later.build_run_config(candidate, seed=43)
    for run, seed in ((run29, 29), (run43, 43)):
        assert run["training"]["imgsz"] == 256
        assert run["training"]["epochs"] == 30
        assert run["training"]["seed"] == seed
        assert run["training"]["batch"] == 16
        assert run["training"]["amp"] is False
        assert later.shared.training_uses_zero_augmentation(run)
        assert run["phase11_screen"]["paired_seed_ladder"] == [17, 29, 43]
        assert run["phase11_screen"]["keep_allowed"] is False
        assert run["phase11_screen"]["repeat_authorized"] is False
    assert run29["dataset_id"] == run43["dataset_id"] == "Y8-UAV-R256"
    assert run29["weights"] == run43["weights"]
    assert run29["evaluation"] == run43["evaluation"]


def test_paired_control_summaries_exist_for_both_later_seeds():
    for seed in (29, 43):
        b00 = later.control_summary("Y8-UAV-B00", seed)
        r160 = later.control_summary("Y8-UAV-R160", seed)
        assert b00["training"]["seed"] == seed
        assert r160["training"]["seed"] == seed


def test_time_bands_obey_registered_hard_stop():
    candidate = load_candidate()
    assert timing.timing_band(59.99, candidate) == "WITHIN_TARGET"
    assert timing.timing_band(60.0, candidate) == "REQUIRES_SEPARATE_SCIENTIFIC_RUN_AUTHORIZATION"
    assert timing.timing_band(240.0, candidate) == "REQUIRES_SEPARATE_SCIENTIFIC_RUN_AUTHORIZATION"
    assert timing.timing_band(240.01, candidate) == "HARD_STOP_ABOVE_FOUR_HOURS"
