"""Compatibility entry point for uavdamage.experiments.yolo.run_uav_yolo26_single."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.yolo.run_uav_yolo26_single")
