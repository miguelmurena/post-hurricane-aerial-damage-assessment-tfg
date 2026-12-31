"""Miguel's interactive launcher: no installation/download without typed consent."""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import signal
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.classification import uav_pretrained_model_screen as experiment

logger = get_logger(__name__)


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, value):
        self.stream.write(value)
        self.log.write(value)
        return len(value)

    def flush(self):
        self.stream.flush()
        self.log.flush()


@contextmanager
def exclusive_lock():
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / "manual_execution.lock").open("a+") as handle:
        try:
            _platform.lock_exclusive(handle)
        except BlockingIOError:
            raise RuntimeError(
                "An experiment or setup is already running for these models. Wait for it to finish."
            ) from None
        yield


def consent(word, explanation):
    logger.info(explanation, extra={"flush": True})
    experiment.require(
        sys.stdin.isatty(), "Enter authorization in Terminal. Piped or automated responses are not allowed."
    )
    answer = input(f"Type {word} to authorize this action. Any other response cancels: ").strip()
    experiment.require(answer == word, "Cancelled before installation or download.")


def ssl_context():
    import certifi
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(cafile=certifi.where())
    experiment.require(ctx.check_hostname and ctx.verify_mode == ssl.CERT_REQUIRED, "TLS verification required")
    return ctx


class VerifiedRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        host = parsed.hostname or ""
        allowed = host == "huggingface.co" or any(
            host.endswith(suffix) for suffix in (".huggingface.co", ".hf.co", ".xethub.hf.co")
        )
        experiment.require(
            parsed.scheme == "https" and allowed, "Download redirect outside allowed HTTPS storage"
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def vendor_path():
    p = experiment.OUT / "vendor"
    sys.path.insert(0, str(p))
    importlib.invalidate_caches()
    # No HF token, telemetry, implicit network, or alternate timm architecture.
    for name, value in {"HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_XET": "1",
                        "TIMM_USE_NAFLEX": "0", "HF_HOME": str(experiment.OUT / "hf_cache"),
                        "MPLCONFIGDIR": str(experiment.OUT / "matplotlib")}.items():
        os.environ[name] = value
    return p


def verify_vendor(c):
    config = c
    record = experiment.read_json(experiment.OUT / "vendor_complete.json")
    experiment.require(
        record["config_sha256"] == experiment.sha256(experiment.CONFIG), "Vendor setup config changed"
    )
    for name, digest in record["source_hashes"].items():
        experiment.require(
            experiment.sha256(experiment.OUT / "vendor" / name) == digest,
            f"Installed model definition changed: {name}",
        )
    experiment.environment_check(config, vendor=True)


def setup(c):
    config = c
    vendor = vendor_path()
    complete = experiment.OUT / "vendor_complete.json"
    if complete.exists():
        verify_vendor(config)
        logger.info("Libraries already verified. Nothing will be reinstalled.")
        return
    experiment.require(
        not vendor.exists(),
        "Partial installation found. Stop and share this message. Existing files will be preserved.",
    )
    deps = [f"{name}=={version}" for name, version in config["environment"]["vendor"].items()]
    consent(
        "INSTALAR",
        "Four libraries will be installed from PyPI to load these models:\n"
        + "\n".join(deps)
        + f"\nSeparate destination: {vendor}\nThis leaves .venv unchanged and downloads no weights or images. "
        "PyPI will receive requests for those packages. Technical tests will then use synthetic images.",
    )
    import certifi

    env = dict(os.environ)
    env["PIP_CERT"] = certifi.where()
    env["PIP_CACHE_DIR"] = str(experiment.OUT / "pip_cache")
    vendor.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "--no-deps",
            "--only-binary=:all:",
            "--target",
            str(vendor),
            *deps,
        ],
        check=True,
        env=env,
    )
    importlib.invalidate_caches()
    experiment.environment_check(config, vendor=True)
    source_hashes = {}
    for name in (
        "timm/models/eva.py",
        "timm/models/convnext.py",
        "timm/models/_factory.py",
        "timm/layers/pos_embed_sincos.py",
    ):
        source_hashes[name] = experiment.sha256(vendor / name)
    # Three architecture checks on zeros only; these are not scientific runs.
    for model_id in experiment.MODELS:
        encoder = experiment.build_encoder(config, model_id, synthetic=True)
        logger.info(f"Architecture {model_id}: 160×160 input, {encoder.num_features} outputs, frozen: OK")
        del encoder
    experiment.write_json(
        complete,
        {
            "config_sha256": experiment.sha256(experiment.CONFIG),
            "packages": config["environment"]["vendor"],
            "source_hashes": source_hashes,
            "synthetic_architectures_checked": list(experiment.MODELS),
            "scientific_runs": 0,
        },
    )
    logger.info("Libraries ready. Run one model at a time.")


def acquire_weight(c, model_id):
    config = c
    spec = config["models"][model_id]
    path = experiment.OUT / "weights" / f"{model_id}.safetensors"
    if path.exists():
        experiment.require(
            path.stat().st_size == spec["size_bytes"] and experiment.sha256(path) == spec["sha256"],
            "Local weights do not match. Stop without deleting them.",
        )
        logger.info("Local weights verified. No new download.")
        return path
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['filename']}"
    consent(
        "DESCARGAR",
        f"Only the following weights will be downloaded: {spec['display_name']} ({spec['size_bytes'] / 1e6:.1f} MB) "
        f"from Hugging Face and its HTTPS storage. No images will be uploaded.\n"
        f"Version: {spec['revision']}\nLicense: {spec['license']}\nReview the terms: {spec['license_url']}\n"
        "Typing DESCARGAR confirms that you authorize access and have reviewed the terms for these weights.\n"
        f"Local destination excluded from Git: {path}",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".safetensors.part")
    # Technical download retries do not launch/resume scientific training.
    opener = urllib.request.build_opener(VerifiedRedirect(), urllib.request.HTTPSHandler(context=ssl_context()))
    request = urllib.request.Request(url, headers={"User-Agent": "uav-local-research/1.0"})
    size, last = 0, 0
    with opener.open(request, timeout=60) as response, tmp.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            experiment.require(size <= spec["size_bytes"], "Weight exceeds expected size")
            handle.write(chunk)
            if size - last >= 10 * 1024 * 1024:
                logger.info(f"Download: {size / 1e6:.1f}/{spec['size_bytes'] / 1e6:.1f} MB", extra={"flush": True})
                last = size
    experiment.require(
        size == spec["size_bytes"] and experiment.sha256(tmp) == spec["sha256"], "Weight size/hash mismatch"
    )
    tmp.replace(path)
    experiment.write_json(
        path.with_suffix(".provenance.json"),
        {
            "repo": spec["repo"],
            "revision": spec["revision"],
            "sha256": spec["sha256"],
            "size_bytes": size,
            "manual_consent": "DESCARGAR",
        },
    )
    logger.info("Download and SHA-256 digest verified.")
    return path


def progress(model_id, status, **details):
    value = {
        "model_id": model_id,
        "status": status,
        "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **details,
    }
    experiment.write_json(experiment.OUT / "status.json", value)
    # Additive update only: preserve the shadow candidate and all historical gates.
    state = experiment.read_json(experiment.STATE)
    block = state["pretrained_model_screen_seed17"]
    block.setdefault("model_progress", {})[model_id] = value
    if status == "STARTED":
        block.setdefault("consumed_manual_models", []).append(model_id)
    block["completed_models"] = [
        k for k in experiment.MODELS if block.get("model_progress", {}).get(k, {}).get("status") == "COMPLETED"
    ]
    if status == "STOPPED_PARTIAL":
        block["status"] = "PARTIAL_REQUIRES_REVIEW"
    elif len(block["completed_models"]) == 3:
        block["status"] = "COMPLETED_REVIEW_PENDING"
        state["status"] = "PRETRAINED_MODEL_SCREEN_COMPLETED_REVIEW_PENDING"
        state["current_candidate"]["status"] = "COMPLETED_REVIEW_PENDING"
        state["current_review_gate"]["training_authorized"] = False
        state["current_review_gate"]["new_inference_authorized"] = False
        state["current_review_gate"]["required_action"] = (
            "Review the fixed comparison; further seeds or fine-tuning need separate authorization."
        )
    experiment.write_json(experiment.STATE, state)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Three models, one manual experiment per model. Laura remains isolated."
    )
    p.add_argument("action", choices=["prepare", "setup", "dinov3", "convnextv2", "lingbot", "compare"])
    args = p.parse_args(argv)
    if experiment.REGISTRATION.exists():
        record = experiment.read_json(experiment.REGISTRATION)
        experiment.require(
            not record["status"].startswith("SUPERSEDED"),
            "This crop classification launcher has been replaced. Use bash "
            "scripts/run_uav_pretrained_segmentation.sh setup.",
        )
    experiment_config = experiment.load_config()
    experiment.metrics.branch_check()
    experiment.environment_check(experiment_config)
    if args.action == "prepare":
        # Offline preparation only; caller registers sources after tests/docs are final.
        folds, audit = experiment.audit_data(experiment_config, assets=True)
        experiment.make_visual_audit(experiment_config, folds, audit)
        experiment.write_json(experiment.OUT / "preparation_audit.json", audit)
        logger.info(f"Offline preparation: {audit['unique_samples']} buildings, 5 sources, zero final-event reads.")
        return
    experiment.registration_check(experiment_config)
    with exclusive_lock():
        if args.action == "compare":
            report = experiment.comparison_report(experiment_config)
            logger.info(f"Report: {report}")
            return
        vendor_path()
        if args.action == "setup":
            setup(experiment_config)
            return
        model_id = args.action
        verify_vendor(experiment_config)
        folder = experiment.OUT / "models" / model_id
        if (folder / "complete.json").exists():
            experiment.verify_candidate(experiment_config, model_id)
            logger.info("Completed experiment verified. Training and extraction will not repeat.")
        else:
            experiment.require(
                not folder.exists(),
                "This experiment is partial. Do not repeat, resume or delete without separate authorization.",
            )
            block = experiment.read_json(experiment.STATE)["pretrained_model_screen_seed17"]
            experiment.require(
                block["status"] != "PARTIAL_REQUIRES_REVIEW",
                "Another model in this block is incomplete. Review that error before continuing.",
            )
            # Check data BEFORE a download or any scientific model access.
            experiment.audit_data(experiment_config, assets=True)
            weight = acquire_weight(experiment_config, model_id)
            log_dir = experiment.OUT / "logs"
            log_dir.mkdir(exist_ok=True)
            with (log_dir / f"{model_id}_{time.strftime('%Y%m%d_%H%M%S')}.log").open("a") as log:
                previous = sys.stdout
                sys.stdout = Tee(previous, log)
                try:
                    experiment.run_candidate(
                        experiment_config,
                        model_id,
                        weight,
                        lambda status, **details: progress(model_id, status, **details),
                    )
                finally:
                    sys.stdout = previous
        report = experiment.comparison_report(experiment_config)
        logger.info(
            f"COMPLETE: {model_id}, 5/5 classifiers, epoch 30.\nReport: {report}\n"
            "Run the next model manually. It will not start automatically."
        )


def terminate(signum, frame):
    raise KeyboardInterrupt(f"Signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        logger.error(
            f"\nSTOPPED: {exc}\nKeep the files and share this message if the experiment had started.",
            extra={"stderr": True},
        )
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
