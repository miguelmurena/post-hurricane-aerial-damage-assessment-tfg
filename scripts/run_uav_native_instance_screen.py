"""Compatibility entry point for uavdamage.experiments.classification.run_uav_native_instance_screen."""
if __package__:
    from ._compat import forward
else:
    from _compat import forward
forward(__name__, "uavdamage.experiments.classification.run_uav_native_instance_screen")
