"""Cross-check reviewed decisions without changing earlier experiment receipts."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "reports/decisions.json"
DECISIONS = json.loads(INDEX.read_text(encoding="utf-8"))["decisions"]

# A verdict can appear more than once in a report, sometimes for another candidate.
# Match the sentence that closes the specific review, including the decision's scope.
VERDICTS = {
    "UAV-P05-POLYGON-ALIGNMENT-BUFFER": "{} the deterministic 10% buffer",
    "Y8-UAV-P03-MEDIAN3": "The pipeline decision is therefore {}, no later P03 seed",
    "Y8-UAV-P04-MASK": "the operational pipeline decision is {}. The current pipeline",
    "Y8-UAV-P09-ATTENUATED": "its operational pipeline decision is {}; B00 remains unchanged",
    "Y8-UAV-A03-CROP90-R160": "A03 is closed as {} with no later seeds",
    "Y8-UAV-A06-BALANCED-R160": "its operational pipeline decision is {} because it lowers",
    "Y8-UAV-A05-SHADOW10-25-R160": "A05 remains {} — INCONCLUSIVE",
    "Y8-UAV-A07-GAUSSIAN-R160": "Miguel has closed it operationally as {}",
    "Y8-UAV-R160": "The frozen rules yield R160 {}",
    "Y8-UAV-A01-FLIPS-HV-R160": "and FLIPS {}. No scientific gate",
    "Y8-UAV-ORTHO-FLIPS-S17": "Scientific decision remains {}, screen FAIL_REGISTERED_CRITERIA",
    "UAV-HYBRID-SELECTIVE-MARGIN020-R160-S17": "Decision: {} for this fixed rule at seed 17",
    "UAV-HYBRID-SEVERE-UNION-R160-S17": "Operationally complete and reviewed; scientific {}",
    "UAV-RTMDET-FIVE-ORTHO-R160-S17": "Operationally complete and validated; scientific decision {}",
}


def test_every_indexed_decision_has_a_review_check():
    assert DECISIONS.keys() == VERDICTS.keys()


@pytest.mark.parametrize("experiment", DECISIONS)
def test_review_matches_index_and_final_export(experiment):
    entry = DECISIONS[experiment]
    status = entry["reviewed_status"]
    assert status in {"KEEP", "REJECT", "PENDING", "BLOCKED", "NEEDS FULL DATA"}
    review = (ROOT / entry["review"]).read_text(encoding="utf-8")
    text = " ".join(review.replace("*", "").replace("`", "").split())
    assert VERDICTS[experiment].format(status) in text

    # A preparation audit may legitimately predate the final decision.
    record = json.loads((ROOT / entry["record"]).read_text(encoding="utf-8"))
    if "final_record" in entry:
        final = json.loads((ROOT / entry["final_record"]).read_text(encoding="utf-8"))
        assert final["decision"] == status
    if entry["record"].startswith("reports/comparisons/"):
        assert record.get("experiment_id", experiment) == experiment
        assert record["scientific_decision"] == status
        if "scientific_decision" in record.get("guardrails_vs_yolo", {}):
            assert record["guardrails_vs_yolo"]["scientific_decision"] == status
