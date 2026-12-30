"""Configure portable test discovery and opt-in checks on archived results."""

import pytest

# These modules import the native operators from the separate RTMDet environment.
collect_ignore = ["test_uav_rtmdet_adapter.py", "test_uav_rtmdet_split.py"]

# These audits read saved runs, ignored handoff records, or a local vendor directory.
_LOCAL_EVIDENCE_MODULES = {
    "test_uav_rtmdet_preparation",
    "test_yolov8_uav_advisor_augmentations",
    "test_yolov8_uav_p07_gsd03_r160_audit",
    "test_yolov8_uav_pending_preprocessing_audit",
    "test_yolov8_uav_phase11_frozen_implementation",
    "test_yolov8_uav_phase11_p07_direct",
    "test_yolov8_uav_phase11_p08_rgb255",
    "test_yolov8_uav_phase11_p09_attenuated",
    "test_yolov8_uav_phase11_registry",
    "test_yolov8_uav_preprocessing_freeze",
}

_LOCAL_EVIDENCE_TESTS = {
    "test_uav_hybrid_finetune": {
        "test_actual_mobilenet_and_dino_backbones_receive_gradients_and_change",
    },
    "test_uav_hybrid_nested_orthomosaics": {
        "test_real_metadata_has_five_clean_nested_partitions_and_exact_oof_coverage",
    },
    "test_uav_hybrid_single": {
        "test_actual_random_architectures_match_prepared_feature_dimensions",
    },
    "test_yolov8_uav_b00_seed59_scientific": {
        "test_completed_summary_preserves_population_and_final_event_seal",
        "test_handoff_records_all_30_epochs_and_570_evaluations",
        "test_operational_state_preserves_b00_and_r160_after_confirmation",
    },
    "test_yolov8_uav_b00_seed71_scientific": {
        "test_b00_and_following_r160_seed71_are_complete",
        "test_completed_run_preserves_population_and_final_event_seal",
        "test_completed_seed59_sequence_is_frozen_by_hash",
        "test_next_run_remains_separately_gated",
        "test_operational_state_closes_b00_seed71",
    },
    "test_yolov8_uav_bootstrap_pilot_execution": {
        "test_full_saved_control_fixture_has_zero_deltas_without_model_or_inference",
    },
    "test_yolov8_uav_flips_seed59_scientific": {
        "test_completed_r160_seed59_is_the_frozen_paired_control",
        "test_completed_reports_and_four_seed_interim_are_preserved",
        "test_four_seed_primary_interim_recomputes_from_frozen_comparisons",
        "test_operational_state_matches_completed_flips_seed59",
    },
    "test_yolov8_uav_flips_seed71_scientific": {
        "test_completed_r160_seed71_and_keep_are_hash_frozen",
        "test_completed_run_preserves_population_and_seal",
        "test_flips_seed71_destinations_are_complete",
        "test_handoff_and_five_seed_confirmation_record_reject",
        "test_operational_state_closes_only_the_sixth_run",
    },
    "test_yolov8_uav_orthomosaic_flips_brightness_seed17": {
        "test_deadline_and_metric_definition_cannot_expand",
        "test_frozen_brightness_and_flip_parameters_cannot_change",
        "test_full_saved_control_fixture_has_zero_deltas_without_model_or_inference",
        "test_only_five_first_block_runs_and_frozen_inputs",
    },
    "test_yolov8_uav_orthomosaic_flips_seed17": {
        "test_deadline_and_metric_definition_cannot_expand",
        "test_full_saved_control_fixture_has_zero_deltas_without_model_or_inference",
        "test_only_five_first_block_runs_and_frozen_inputs",
    },
    "test_yolov8_uav_orthomosaic_looo": {
        "test_public_audit_matches_frozen_config",
        "test_recorded_protocol_keeps_execution_locked",
    },
    "test_yolov8_uav_orthomosaic_resampling_seed17": {
        "test_completed_result_has_independent_validation",
    },
    "test_yolov8_uav_orthomosaic_shadow_confirmation": {
        "test_current_gate_blocks_every_execution_path",
        "test_known_seed17_report_reproduces_failed_screen_and_renderer",
        "test_main_denies_before_preflight_or_worker_spawn",
        "test_only_seed_and_treatment_change_in_resolved_runs",
        "test_preparation_recipe_and_three_blocks_are_fixed",
        "test_template_only_changes_seed_and_cannot_be_used_as_control43",
        "test_training_and_new_evaluation_deny_before_model_or_inference",
    },
    "test_yolov8_uav_orthomosaic_shadow_seed17": {
        "test_deadline_and_metric_definition_cannot_expand",
        "test_full_saved_control_fixture_has_zero_deltas_without_model_or_inference",
        "test_historical_shadow_parameters_cannot_change",
        "test_only_five_first_block_runs_and_frozen_inputs",
    },
    "test_yolov8_uav_overnight_r160": {
        "test_balanced_sampling_is_tempered_and_deterministic",
        "test_complete_comparison_payload_against_r160",
        "test_full_evaluation_schema_is_sanitized_before_comparison",
        "test_profiles_are_exact_and_train_only",
        "test_r160_dataset_remains_frozen",
    },
    "test_yolov8_uav_paired_seed29": {
        "test_only_paired_seed_changes",
    },
    "test_yolov8_uav_phase10_feasibility": {
        "test_materialized_resolution_variants_match_the_frozen_population",
        "test_one_epoch_arguments_keep_training_controls_fixed",
    },
    "test_yolov8_uav_phase10_multiseed": {
        "test_all_paired_inputs_pass_fail_closed_checks",
    },
    "test_yolov8_uav_phase10_screen": {
        "test_both_materialized_variants_pass_fail_closed_input_checks",
    },
    "test_yolov8_uav_phase10_variants": {
        "test_frozen_effective_population_is_unchanged",
    },
    "test_yolov8_uav_phase11": {
        "test_all_variants_pass_frozen_input_and_final_event_checks",
        "test_exact_flip_rotation_raster_effect_passes_geometry_gate",
        "test_translation_candidate_passes_registered_geometry_gate",
    },
    "test_yolov8_uav_phase11_p02_autocontrast": {
        "test_config_and_individual_state_close_seed17_without_unlocking_more_work",
        "test_no_training_and_loader_audits_pass",
        "test_scientific_result_is_complete_inconclusive_and_not_keep",
        "test_timing_epoch_passes_without_unlocking_scientific_training",
    },
    "test_yolov8_uav_phase11_p03_median3": {
        "test_config_records_p03_closure_and_current_p04_state",
        "test_scientific_runner_is_exactly_one_seed17_30_epoch_p03_run",
        "test_shared_evidence_accepts_current_status_but_keeps_immutable_gates",
        "test_timing_result_passes_and_runner_refuses_a_repeat",
    },
    "test_yolov8_uav_phase11_p04_mask": {
        "test_config_records_owner_closure_and_retains_b00",
        "test_scientific_runner_refuses_repeat_after_completed_result",
        "test_shared_population_and_final_event_gate_remain_valid",
        "test_timing_runner_refuses_retry_without_new_authorization",
    },
    "test_yolov8_uav_phase11_p06_combo_m10_r160": {
        "test_materialized_candidate_and_evaluation_targets_are_registered",
        "test_scientific_config_uses_frozen_targets_and_separate_output",
        "test_training_config_is_portable_and_changes_no_training_controls",
    },
    "test_yolov8_uav_phase11_p06_r256": {
        "test_local_workflow_records_resolution_closure_and_external_combo_boundary",
        "test_paired_control_summaries_exist_for_both_later_seeds",
        "test_r256_materialized_fingerprints_are_frozen",
        "test_sanitized_control_metrics_use_nested_report_schema",
    },
    "test_yolov8_uav_phase11_parameter_proposals": {
        "test_a03_is_adaptive_and_guarantees_b00_visible_retention",
        "test_a05_proxy_is_not_mislabeled_as_observed_shadow",
        "test_audit_uses_train_only_and_no_candidate_results",
        "test_no_training_download_or_install_was_used",
        "test_p09_smallest_passing_blur_and_half_attenuation_are_proposed",
    },
    "test_yolov8_uav_phase9_baseline": {
        "test_frozen_full_manifest_passes_pretraining_checks",
    },
    "test_yolov8_uav_r160_confirmation_timing": {
        "test_operational_state_preserves_timing_after_confirmation_completion",
        "test_sanitized_result_contains_timing_but_no_quality_metrics",
        "test_zero_epoch_preflight_preserves_population_and_final_event_seal",
    },
    "test_yolov8_uav_r160_flips_five_seed_confirmation": {
        "test_frozen_no_training_preflight_is_preserved_after_flips_seed71",
        "test_operational_state_closes_flips_seed71_after_confirmation",
    },
    "test_yolov8_uav_r160_flips_five_seed_scientific": {
        "test_operational_state_keeps_broad_runner_blocked_after_confirmation",
    },
    "test_yolov8_uav_r160_seed59_scientific": {
        "test_completed_b00_seed59_is_the_frozen_paired_control",
        "test_completed_summary_preserves_population_and_final_event_seal",
        "test_handoff_and_paired_comparison_record_the_complete_result",
        "test_operational_state_preserves_r160_result_after_confirmation",
    },
    "test_yolov8_uav_r160_seed71_scientific": {
        "test_b00_seed71_is_complete_and_hash_frozen",
        "test_completed_run_preserves_population_and_seal",
        "test_handoff_and_five_seed_confirmation_record_keep",
        "test_operational_state_preserves_the_fifth_run_after_confirmation",
        "test_r160_and_flips_seed71_are_complete",
    },
    "test_yolov8_uav_severe_positive_loss": {
        "test_preparation_refuses_execution_and_method_drift",
    },
    "test_yolov8_uav_stratified_bootstrap": {
        "test_preparation_does_not_authorize_or_choose_pending_decisions",
    },
}


def pytest_addoption(parser):
    parser.addoption(
        "--local-evidence",
        action="store_true",
        help="Include audits that require the original local experiment files.",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--local-evidence"):
        return
    local_evidence = pytest.mark.skip(reason="Requires archived experiment files or the local vendor directory")
    for item in items:
        module = item.path.stem
        if module in _LOCAL_EVIDENCE_MODULES or item.name in _LOCAL_EVIDENCE_TESTS.get(module, ()):
            item.add_marker(local_evidence)
