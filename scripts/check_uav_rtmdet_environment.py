"""Compatibility entry point for uavdamage.experiments.rtmdet.check_uav_rtmdet_environment."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.rtmdet.check_uav_rtmdet_environment")
