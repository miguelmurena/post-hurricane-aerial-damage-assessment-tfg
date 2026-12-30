#!/usr/bin/env python3
"""Finish the manual ten-run classification block without an elapsed-time limit."""
from __future__ import annotations

import argparse
import gc
import os
import ssl
import subprocess
import sys
import time
import urllib.request

import certifi

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.classification import uav_mobilenet_classifier as rt

logger = get_logger(__name__)


def check_registration():
    rt.branch_check()
    registration = rt.read_json(rt.OUT / "runtime_registration.json")
    rt.require(registration["config_sha256"] == rt.sha256(rt.CONFIG), "Frozen config changed")
    for name, digest in registration["source_hashes"].items():
        rt.require(rt.sha256(rt.ROOT / name) == digest, f"Frozen source changed: {name}")
    gate = rt.read_json(rt.STATE)["current_review_gate"]
    rt.require(gate["candidate"] == rt.EXPERIMENT and gate["training_authorized"] and gate["new_inference_authorized"],
               "The current local state does not authorize this block.")


def verified_download_context():
    """Supplement Python's default trust roots with the already installed CA set.

    Python.org macOS installs may lack their default OpenSSL certificate file.
    Keep any configured roots and enforce certificate AND hostname verification.
    No system settings, environment variables or installed packages are changed.
    """
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    rt.require(context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED,
               "TLS certificate and hostname verification must remain enabled")
    return context


def has_matching_download_consent(spec, approval_path):
    if not approval_path.is_file():
        return False
    try:
        saved = rt.read_json(approval_path)
    except (ValueError, OSError):
        return False
    return (isinstance(saved, dict) and saved.get("consent") == "DESCARGAR"
            and saved.get("url") == spec["url"]
            and saved.get("destination") == spec["local_path"]
            and saved.get("maximum_bytes") == spec["maximum_bytes"])


def ensure_weights(config, ask=input):
    spec = config["weights"]
    path = rt.ROOT / spec["local_path"]
    approval_path = rt.OUT / "weight_download_authorization.json"
    pin_path = rt.OUT / "weight_registration.json"
    if not path.is_file():
        # A failed TLS attempt does not revoke explicit consent for this artifact.
        # Reuse it only for the exact URL, destination and bounded download size.
        if has_matching_download_consent(spec, approval_path):
            logger.info("Reusing your authorization to finish downloading the same weights.", extra={"flush": True})
        else:
            logger.info("\nThe pretrained ImageNet weights are missing (about 10 MB).")
            logger.info("The weights will be downloaded from the official PyTorch server:")
            logger.info(spec["url"])
            logger.info(f"The only destination is: {path}")
            logger.info("No dependencies will be installed and no project images will be uploaded.")
            logger.info("AGENTS.md requires explicit authorization before accessing external services.")
            answer = ask("To authorize this download only, type DESCARGAR and press Enter: ").strip()
            rt.require(answer == "DESCARGAR", "Download not authorized. No training has started.")
            rt.write_json(
                approval_path,
                {
                    "url": spec["url"],
                    "maximum_bytes": spec["maximum_bytes"],
                    "destination": spec["local_path"],
                    "consent": answer,
                    "scope": "one official pretrained checkpoint download; no other external access",
                    "unix_time": time.time(),
                },
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                return None

        opener = urllib.request.build_opener(
            NoRedirect(), urllib.request.HTTPSHandler(context=verified_download_context())
        )
        count, start = 0, time.monotonic()
        try:
            with opener.open(spec["url"], timeout=30) as response, temporary.open("wb") as target:
                rt.require(response.status == 200, "Download failed")
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    rt.require(
                        count <= spec["maximum_bytes"] and time.monotonic() - start < 120,
                        "Download size/time limit exceeded",
                    )
                    target.write(chunk)
            rt.require(
                rt.sha256(temporary).startswith(spec["sha256_prefix"]), "Official checkpoint hash mismatch"
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    digest = rt.sha256(path)
    rt.require(digest.startswith(spec["sha256_prefix"]), "Pretrained file hash mismatch")
    if pin_path.exists():
        rt.require(rt.read_json(pin_path)["sha256"] == digest, "Pinned initialization changed")
    else:
        rt.write_json(
            pin_path,
            {
                "sha256": digest,
                "size_bytes": path.stat().st_size,
                "url": spec["url"],
                "official_hash_prefix": spec["sha256_prefix"],
            },
        )
    # Validate strict loading and all classifier outputs before any scientific run.
    model = rt.build_model(config, path)
    model.eval()
    with rt.torch.inference_mode():
        logits = model(rt.torch.zeros(2, 3, 160, 160))
    rt.require(
        logits.shape == (2, 4) and rt.torch.isfinite(logits).all().item(), "Invalid pretrained classifier"
    )
    rt.write_json(
        rt.OUT / "pretrained_model_check.json",
        {
            "status": "PASS",
            "weight_sha256": digest,
            "initial_state_sha256": rt.state_hash(model),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "synthetic_input_only": True,
            "scientific_epochs_started": 0,
        },
    )
    del model
    gc.collect()


def next_action(progress, output):
    if (output / "training_complete.json").is_file():
        rt.require(progress.get("started", False), "Completed output without registered launch")
        return "VERIFY_AND_EVALUATE"
    rt.require(not progress.get("started", False) and not output.exists(),
               "A partial training run exists. It will not resume or repeat automatically. Check estado_es.md.")
    return "TRAIN"


def run_block(config, guard=lambda: None):
    status_path = rt.OUT / "block_status.json"
    progress = rt.read_json(status_path)["runs"] if status_path.exists() else {}
    rt.require(set(progress) <= {r["run_id"] for r in config["runs"]}, "Unexpected run in ledger")
    try:
        prep, _ = rt.preflight(config, guard)
        folds = {f["fold_id"]: f for f in prep["folds"]}
        for run in config["runs"]:
            guard()
            rid, fold = run["run_id"], folds[run["fold_id"]]
            value = progress.setdefault(rid, {"started": False, "trained": False, "evaluated": False})
            output = rt.OUT / "runs" / rid
            action = next_action(value, output)
            if action == "TRAIN":
                value["started"] = True
                rt.update_progress("RUNNING", progress)
                rt.train(config, run, fold, guard)
            rt.verify_training(config, run, fold)
            value["trained"] = True
            rt.update_progress("RUNNING", progress)
            rt.fixed_evaluation(config, run, fold, guard)
            value["evaluated"] = True
            rt.update_progress("RUNNING", progress)
            gc.collect()
        rt.report(config, prep, guard)
        rt.update_progress("COMPLETED", progress)
        logger.info("\nCOMPLETE: ten MobileNetV3 Small training runs and ten evaluations.")
        logger.info(f"Report: {rt.OUT / 'resultado_es.md'}")
        logger.info("No other models, candidates or seeds will start.")
        return 0
    except BaseException as exc:
        rt.update_progress("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "BLOCKED", progress, str(exc))
        raise


def supervise(command, grace=10):
    process = subprocess.Popen(command, cwd=rt.ROOT, **_platform.process_group_options())
    try:
        return process.wait()
    except KeyboardInterrupt:
        try:
            _platform.signal_group(process)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            _platform.signal_group(process, True)
            process.wait()
        if (rt.OUT / "block_status.json").exists():
            progress = rt.read_json(rt.OUT / "block_status.json")["runs"]
            rt.update_progress(
                "INTERRUPTED", progress, "Interrupted by user. Partial training runs will not be repeated."
            )
        return 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--check", action="store_true", help="Offline data audit only; no model or training")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = rt.read_json(rt.CONFIG)
    check_registration()
    rt.require(
        config["block_budget"] == {"maximum_wall_seconds": None, "termination_grace_seconds": 10},
        "This block must run without a time limit and remains limited to ten training runs.",
    )
    if args.check:
        rt.preflight(config)
        logger.info("PASS: data and splits verified. No training or downloads.")
        return 0
    if args.worker:
        rt.require(
            os.environ.get("UAV_MNV3_PARENT_PID") == str(os.getppid()),
            "Only the main command can start the worker.",
        )
        return run_block(config)
    with (rt.OUT / "execution.lock").open("a") as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            raise RuntimeError("This block is already running in another terminal.") from None
        ensure_weights(config)
        budget = config["block_budget"]
        os.environ["UAV_MNV3_PARENT_PID"] = str(os.getpid())
        return supervise(
            [
                sys.executable,
                "-m",
                "uavdamage.experiments.classification.run_uav_mobilenet_v3_small_seed17",
                "--worker",
            ],
            grace=budget["termination_grace_seconds"],
        )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError) as error:
        logger.error(f"STOPPED: {error}", extra={"stderr": True})
        raise SystemExit(1) from error
