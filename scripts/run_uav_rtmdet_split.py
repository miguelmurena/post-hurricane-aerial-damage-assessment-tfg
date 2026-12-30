"""Compatibility entry point for uavdamage.experiments.rtmdet.run_uav_rtmdet_split."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.rtmdet.run_uav_rtmdet_split")
