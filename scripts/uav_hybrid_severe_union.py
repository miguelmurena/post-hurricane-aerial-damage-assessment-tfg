"""Compatibility entry point for uavdamage.experiments.hybrid.uav_hybrid_severe_union."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.hybrid.uav_hybrid_severe_union")
