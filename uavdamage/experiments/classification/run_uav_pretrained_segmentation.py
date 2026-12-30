"""Individual manual segmentation+damage launches with explicit external consent."""
from __future__ import annotations

import argparse
import signal
import sys
import time
from contextlib import contextmanager

from uavdamage.experiments.classification import run_uav_pretrained_model_screen as infrastructure
from uavdamage.experiments.classification import uav_pretrained_model_screen as shared
from uavdamage.experiments.classification import uav_pretrained_segmentation as experiment


@contextmanager
def execution_workspace():
    # Reuse the audited installer/downloader without changing any legacy file,
    # config or cache. Constants are redirected only in this Python process.
    previous_output, previous_config = shared.OUT, shared.CONFIG
    shared.OUT, shared.CONFIG = experiment.OUT, experiment.CONFIG
    try:
        yield
    finally:
        shared.OUT, shared.CONFIG = previous_output, previous_config


def progress(model_id, status, **details):
    value = {"model_id": model_id, "status": status,
             "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **details}
    experiment.write_json(experiment.OUT / "status.json", value)
    state = experiment.read_json(experiment.STATE)
    block = state["pretrained_segmentation_seed17"]
    block.setdefault("model_progress", {})[model_id] = value
    if status == "STARTED":
        block.setdefault("consumed_manual_models", []).append(model_id)
        block["status"] = "RUNNING_MANUAL"
        state["current_candidate"].update(status="RUNNING_MANUAL", current_run=model_id)
    block["completed_models"] = [k for k in experiment.MODELS
                                  if block["model_progress"].get(k, {}).get("status") == "COMPLETED"]
    block["completed_new_runs"] = 5 * len(block["completed_models"])
    if status == "STOPPED_PARTIAL":
        block["status"] = "PARTIAL_REQUIRES_REVIEW"
        state["status"] = "PRETRAINED_SEGMENTATION_PARTIAL_REQUIRES_REVIEW"
        state["current_review_gate"].update(training_authorized=False, new_inference_authorized=False,
                                            required_action="Review partial run before any retry, resume or next model.")
    elif len(block["completed_models"]) == 3:
        block["status"] = "COMPLETED_REVIEW_PENDING"
        state["status"] = "PRETRAINED_SEGMENTATION_COMPLETED_REVIEW_PENDING"
        state["current_candidate"].update(status="COMPLETED_REVIEW_PENDING", current_run=None)
        state["current_review_gate"].update(training_authorized=False, new_inference_authorized=False,
                                            authorized_new_runs=0, authorized_blocks=[],
                                            required_action="Review same-endpoint results; further seeds/methods require separate authorization.")
    elif status == "COMPLETED":
        block["status"] = "PREPARED_REMAINING_MANUAL_MODELS"
        state["current_candidate"].update(status="PREPARED_REMAINING_MANUAL_MODELS", current_run=None)
    experiment.write_json(experiment.STATE, state)


def assert_new_launch_allowed(c, model_id):
    experiment.require(model_id in c["authorization"]["manual_models"], "Model outside manual scope")
    block = experiment.read_json(experiment.STATE)["pretrained_segmentation_seed17"]
    experiment.require(block["status"] != "PARTIAL_REQUIRES_REVIEW",
                       "Un experimento quedó parcial. Revisa el error antes de avanzar, repetir o reanudar.")
    experiment.require(model_id not in block.get("consumed_manual_models", []), "This manual model scope was already consumed")
    experiment.require(not (experiment.OUT / "models" / model_id).exists(), "Partial experiment; do not overwrite/retry")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Tres sistemas de segmentación y daño comparados con YOLOv8n-seg.")
    parser.add_argument("action", choices=["prepare", "setup", *experiment.MODELS, "compare"])
    args = parser.parse_args(argv)
    c = experiment.load_config()
    shared.metrics.branch_check()
    shared.environment_check(c)
    if args.action == "prepare":
        folds, targets, audit, target_pins = experiment.data_and_targets(c, assets=True)
        yolo_records, reference_pins = experiment.historical_yolo(c, folds, verify_checkpoints=True)
        with execution_workspace():
            shared.make_visual_audit(c, folds, audit)
        experiment.write_json(experiment.OUT / "preparation_audit.json", audit)
        experiment.write_json(experiment.OUT / "preparation_reference_pins.json", {**target_pins, **reference_pins})
        experiment.write_json(experiment.OUT / "historical_yolo_recomputed.json", experiment.grouped_metrics(yolo_records, c))
        experiment.save_target_audit(c, folds, targets, audit)
        print(f"Preparación offline: {len(targets)} máscaras exactas; YOLO recalculado; cero entrenamiento nuevo.")
        return
    experiment.registration_check(c)
    with execution_workspace(), infrastructure.exclusive_lock():
        if args.action == "compare":
            report = experiment.comparison(c)
            print(f"Informe de comparación: {report}")
            return
        infrastructure.vendor_path()
        if args.action == "setup":
            infrastructure.setup(c)
            for model_id in experiment.MODELS:
                encoder = shared.build_encoder(c, model_id, synthetic=True)
                maps = experiment.spatial_features(encoder, model_id, __import__("torch").zeros(2, 3, 160, 160))
                print(f"{model_id}: mapas espaciales {tuple(maps.shape)}, segmentación: OK")
                del encoder
            return
        model_id = args.action
        infrastructure.verify_vendor(c)
        folder = experiment.OUT / "models" / model_id
        if (folder / "complete.json").exists():
            experiment.verify_candidate(c, model_id)
            print("Resultado completo verificado; no se repite entrenamiento ni extracción.")
        else:
            assert_new_launch_allowed(c, model_id)
            experiment.data_and_targets(c, assets=True)
            weights = infrastructure.acquire_weight(c, model_id)
            logs = experiment.OUT / "logs"
            logs.mkdir(exist_ok=True)
            with (logs / f"{model_id}_{time.strftime('%Y%m%d_%H%M%S')}.log").open("a") as log:
                previous_out, previous_err = sys.stdout, sys.stderr
                sys.stdout, sys.stderr = infrastructure.Tee(previous_out, log), infrastructure.Tee(previous_err, log)
                try:
                    experiment.run_candidate(c, model_id, weights,
                                             lambda status, **details: progress(model_id, status, **details))
                finally:
                    sys.stdout, sys.stderr = previous_out, previous_err
        report = experiment.comparison(c)
        print(f"TERMINADO: {model_id}; 5/5 modelos de segmentación y daño, época 30.\nInforme: {report}\n"
              "Ejecuta el siguiente comando solo después de revisar que este terminó correctamente.")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, infrastructure.terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"\nDETENIDO: {exc}\nConserva los archivos; un experimento parcial necesita revisión antes de continuar.", file=sys.stderr)
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
