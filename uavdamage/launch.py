"""Run a checkout launcher without Bash. See python -m uavdamage.launch --help."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from uavdamage._logging import get_logger
from uavdamage._paths import ROOT
from uavdamage._platform import venv_python

logger = get_logger(__name__)

DIRECT = {
    "evaluate_yolov8_uav_flips_or_alerts_seed17",
    "run_uav_pretrained_model_screen",
    "run_uav_pretrained_segmentation",
}
SETTINGS = {
    "run_uav_hybrid_finetune": "uav_hybrid_finetune_seed17",
    "run_uav_hybrid_five_orthomosaics": "uav_hybrid_five_orthomosaics_seed17",
    "run_uav_hybrid_fixed_kennedy": "uav_hybrid_fixed_kennedy_seed17",
    "run_uav_hybrid_nested_orthomosaics": "uav_hybrid_nested_orthomosaics_seed17",
    "run_uav_hybrid_single": "uav_hybrid_single_kennedy_seed17",
    "run_uav_native_instance_screen": "uav_native_instance_screen_seed17",
    "run_uav_yolo11_single": "uav_yolo11_single_kennedy_seed17",
    "run_uav_yolo26_single": "uav_yolo26_single_kennedy_seed17",
}
RTMDET = {"run_uav_rtmdet", "run_uav_rtmdet_split"}
MOBILE = "run_uav_mobilenet_v3_small_seed17"
SHADOW = "run_yolov8_uav_orthomosaic_shadow_confirmation"
REPEAT = "run_yolov8_uav_repeat_factor_seed17"
LOGGED = {
    MOBILE, SHADOW, REPEAT,
    "run_yolov8_uav_bootstrap_pilot_seed17",
    "run_yolov8_uav_orthomosaic_flips_brightness_seed17",
    "run_yolov8_uav_orthomosaic_flips_seed17",
    "run_yolov8_uav_orthomosaic_shadow_seed17",
    "run_yolov8_uav_paired_seed29",
}
LAUNCHERS = DIRECT | SETTINGS.keys() | RTMDET | LOGGED


def arguments(name, args):
    """Validate launcher arguments and return the flags expected by its driver."""
    if name not in LAUNCHERS:
        raise SystemExit("Unknown launcher. Use --help for the list.")
    if name == SHADOW:
        if len(args) != 1 or args[0] not in ("shadow29", "control43", "shadow43"):
            raise SystemExit("Specify shadow29, control43 or shadow43.")
        return ["--execute", "--block", *args]
    if name in LOGGED:
        if args:
            raise SystemExit("This launcher takes no arguments and starts execution.")
        return ["--execute"]
    if name == "run_uav_rtmdet_split" and (len(args) != 1 or args[0] not in ("parte1", "parte2", "verify")):
        raise SystemExit("Specify parte1, parte2 or verify.")
    if not args and name in ("run_uav_rtmdet", "run_uav_hybrid_nested_orthomosaics"):
        return ["all"]
    return args


def command(name, args):
    """Resolve the interpreter, child environment and output directory for a registered launcher."""
    flags = arguments(name, args)
    if name not in DIRECT and name != REPEAT:
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True)
        if branch.strip() != "miguel/uav-preprocessing":
            raise SystemExit("Wrong branch. Expected miguel/uav-preprocessing.")
    base = ROOT / "outputs/local_context"
    folder = base / SETTINGS.get(name, name.removeprefix("run_"))
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    venv = ROOT / ".venv"
    if name in RTMDET:
        folder = base / "uav_rtmdet_five_orthomosaics_seed17"
        venv = folder / "environment/venv"
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        env.update(PYTHONNOUSERSITE="1", MPLCONFIGDIR=str(folder / "matplotlib"),
                   XDG_CACHE_HOME=str(folder / "cache"))
    python = venv_python(venv)
    if not python.is_file():
        raise SystemExit(f"Missing interpreter: {python}")
    if name in SETTINGS or (name in LOGGED and name != MOBILE):
        env.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false")
    if name.startswith("run_uav_hybrid_"):
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    if name in SETTINGS:
        env["YOLO_CONFIG_DIR"] = str(folder / "ultralytics_settings")
        if name != "run_uav_native_instance_screen":
            env["MPLCONFIGDIR"] = str(folder / "matplotlib")
    if name == MOBILE:
        env["MPLCONFIGDIR"] = str(folder / "matplotlib_cache")
    return [str(python), "-m", f"scripts.{name}", *flags], env, folder


def main(argv):
    """Run the selected checkout command and return its exit code, mirroring logged output when requested."""
    if not argv or argv[0] in ("-h", "--help"):
        logger.info("Usage: python -m uavdamage.launch NAME [ARGS]")
        logger.info("Like the shell launchers, * starts execution with --execute.")
        for name in sorted(LAUNCHERS):
            logger.info("%s %s", "*" if name in LOGGED else " ", name)
        return 0
    name = argv[0]
    cmd, env, folder = command(name, argv[1:])
    if name in SETTINGS:
        Path(env["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
        if name != "run_uav_native_instance_screen":
            Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    if name not in LOGGED:
        return subprocess.call(cmd, cwd=ROOT, env=env)
    logs = folder / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = logs / (f"{argv[1]}_{stamp}.log" if name == SHADOW else f"terminal_{stamp}_{os.getpid()}.log")
    logger.info(f"Log: {path}", extra={"flush": True})
    with path.open("xb") as log, subprocess.Popen(
        cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as child:
        for chunk in iter(lambda: child.stdout.read1(8192), b""):
            log.write(chunk)
            log.flush()
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
        return child.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
