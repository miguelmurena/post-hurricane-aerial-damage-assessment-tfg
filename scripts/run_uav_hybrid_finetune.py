"""Compatibility entry point for uavdamage.experiments.hybrid.run_uav_hybrid_finetune."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.hybrid.run_uav_hybrid_finetune")
