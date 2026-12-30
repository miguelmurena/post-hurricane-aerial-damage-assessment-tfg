"""Permission/scope guards; these tests do not import the isolated ML packages."""
import unittest

from uavdamage.experiments.rtmdet import check_uav_rtmdet_environment as checker


def state_fixture():
    experiment = "UAV-RTMDET-FIVE-ORTHO-R160-S17"
    return {"current_candidate": {"candidate_id": experiment},
            "rtmdet_five_orthomosaics_seed17": {
                "experiment_id": experiment, "reference_macro_f1": .42357982120034654,
                "reference_population": 3242,
                "environment_setup": {
                    "operation_id": "UAV-RTMDET-ENV-CPU-20261017",
                    "compiled_cpu_operator_check_authorized": True,
                    "pretrained_weight_download_authorized": False,
                    "uav_asset_reads_authorized": False,
                    "real_data_timing_authorized": False,
                    "scientific_training_authorized": False,
                    "final_event_access_authorized": False}}}


class EnvironmentScopeTests(unittest.TestCase):
    def test_artificial_component_scope_is_accepted(self):
        checker.check_scope(state_fixture())

    def test_missing_or_consumed_permission_is_refused(self):
        state = state_fixture()
        state["rtmdet_five_orthomosaics_seed17"]["environment_setup"]["compiled_cpu_operator_check_authorized"] = False
        with self.assertRaisesRegex(RuntimeError, "permission"):
            checker.check_scope(state)

    def test_other_candidate_cannot_use_this_permission(self):
        state = state_fixture()
        state["current_candidate"]["candidate_id"] = "another-experiment"
        with self.assertRaisesRegex(RuntimeError, "Another scientific scope"):
            checker.check_scope(state)

    def test_scientific_work_cannot_be_silently_added_to_artificial_scope(self):
        for field in ("pretrained_weight_download_authorized", "uav_asset_reads_authorized",
                      "real_data_timing_authorized", "scientific_training_authorized", "final_event_access_authorized"):
            state = state_fixture()
            state["rtmdet_five_orthomosaics_seed17"]["environment_setup"][field] = True
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "exclude scientific work"):
                checker.check_scope(state)

    def test_single_source_reference_is_refused(self):
        state = state_fixture()
        state["rtmdet_five_orthomosaics_seed17"]["reference_population"] = 988
        with self.assertRaisesRegex(RuntimeError, "Global reference"):
            checker.check_scope(state)

    def test_network_attempt_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "Network access is disabled"):
            checker.denied("https://example.invalid")


if __name__ == "__main__":
    unittest.main()
