"""Audit the frozen soft-shadow profile on development inputs without a model."""
from __future__ import annotations

from uavdamage._logging import get_logger
from uavdamage.experiments.yolo.orthomosaic.shadow_audit import audit_profile

from uavdamage.experiments.yolo.orthomosaic import yolov8_uav_orthomosaic_shadow_runtime as rt

logger = get_logger(__name__)


def main():
    from uavdamage.experiments.yolo.phase11.yolov8_uav_phase11_frozen_transforms import (
        FrozenA05ShadowTransform,
        a05_parameters,
    )

    rt.require(
        not (rt.OUTPUT / "execution_state.json").exists(),
        "Do not regenerate preparation after execution starts",
    )
    config = rt.read_json(rt.CONFIG)
    rt.validate_config(config)
    out = rt.OUTPUT / "visual_preparation"
    result = audit_profile(rt, config, out, FrozenA05ShadowTransform, a05_parameters)
    rt.write_json(rt.OUTPUT / "geometry_visual_audit.json", result)
    checked, draws = result["transform_checks"], result["parameter_draws_checked"]
    logger.info(
        f"PASS: {checked} renders; {draws} deterministic parameter draws; no model or training.",
        extra={"flush": True},
    )


if __name__ == "__main__":
    main()
