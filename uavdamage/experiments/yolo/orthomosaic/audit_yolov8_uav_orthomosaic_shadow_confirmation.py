"""Audit the frozen soft-shadow profile on development inputs without a model."""
from __future__ import annotations

from uavdamage._logging import get_logger
from uavdamage.experiments.yolo.orthomosaic.shadow_audit import audit_profile

from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_confirmation_runtime as rt

logger = get_logger(__name__)


def audit_seed(seed):
    from uavdamage.experiments.yolo.orthomosaic.yolov8_uav_orthomosaic_shadow_confirmation_trainer import (
        ReplicatedShadowTransform as FrozenA05ShadowTransform,
        replication_parameters as a05_parameters,
    )

    rt.require(
        not (rt.OUTPUT / "execution_state.json").exists(),
        "Do not regenerate preparation after execution starts",
    )
    config = rt.read_json(rt.CONFIG)
    rt.validate_config(config)
    config = rt.for_seed(config, seed)
    out = rt.OUTPUT / f"visual_preparation_seed{seed}"
    result = {"seed": seed, **audit_profile(rt, config, out, FrozenA05ShadowTransform, a05_parameters)}
    checked, draws = result["transform_checks"], result["parameter_draws_checked"]
    logger.info(f"PASS seed{seed}: {checked} renders; {draws} draws; no model or training.", extra={"flush": True})
    return result


def main():
    results = [audit_seed(seed) for seed in (29,43)]
    rt.write_json(rt.OUTPUT/"geometry_visual_audit.json", {
        "status":"PASS", "seed_audits":results,
        "transform_checks":sum(r["transform_checks"] for r in results),
        "parameter_draws_checked":sum(r["parameter_draws_checked"] for r in results),
        "sheets":[sheet for r in results for sheet in r["sheets"]],
        "assistant_visual_review":{"status":"PENDING"},
        "models_loaded":0,"epochs_started":0,"new_inference_calls":0,
    })


if __name__ == "__main__":
    main()
