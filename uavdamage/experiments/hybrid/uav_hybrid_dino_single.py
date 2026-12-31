"""Finish the running Kennedy DINO trial, block later folds, review without models.

The already-loaded five-fold runner cannot reload its Python loop. Its existing
no-overwrite guard rejects each cancelled fold before creating/loading a model.
No pinned training file, configuration or in-memory training is changed.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from zoneinfo import ZoneInfo

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT

logger = get_logger(__name__)

OUT = ROOT / "outputs/local_context/uav_hybrid_finetune_seed17"
STATE = OUT.parent / "yolov8_uav_phase11_individual_candidate_state.json"
CONFIG = ROOT / "configs/uav_hybrid_finetune_seed17.json"
KEPT = "fold_01_kennedy_green"
MARKER = "cancelled_by_owner.json"
EVIDENCE = "quiero hacer que sea solo 1 entrenamiento de 30 epocas para dino, en vez de 150 epocas en total"
AMENDMENT = "DINO-SINGLE-KENNEDY-E30-20261007"


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@contextmanager
def execution_lock():
    with (OUT / "execution.lock").open("a+") as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            yield False
        else:
            yield True


def apply():
    require(
        subprocess.check_output(["git", "branch", "--show-current"], text=True).strip()
        == "miguel/uav-preprocessing",
        "Wrong branch; do not switch",
    )
    config = read(CONFIG)
    folder = OUT / "single_dino_scope_20261007"
    if (folder / "amendment.json").exists():
        return verify_amendment()
    state = read(STATE)
    gate = state["hybrid_finetune_seed17"]
    require(
        gate["status"] == "RUNNING_MANUAL"
        and gate["progress"]["dinov3"]["fold"] == KEPT
        and gate["progress"]["dinov3"]["status"] == "RUNNING",
        "DINO is not in the first running fold; review before changing scope",
    )
    require(gate["progress"]["mobilenet"]["status"] == "COMPLETED", "MobileNet must remain completed")
    require(
        gate["assistant_scientific_execution_authorized"] is False
        and gate["final_event_access_authorized"] is False,
        "Local/manual guard changed",
    )
    cancelled = [f["fold_id"] for f in config["folds"] if f["fold_id"] != KEPT]
    require(len(cancelled) == 4, "Unexpected fold plan")
    require(
        all(not (OUT / "models/dinov3" / fid).exists() for fid in cancelled),
        "A later DINO fold already exists; do not overwrite",
    )
    with execution_lock() as free:
        require(not free, "The training process no longer holds its execution lock; review first")
    folder.mkdir()
    write(folder / "prior_state.json", state)
    write(folder / "prior_registration.json", read(OUT / "registration.json"))
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        (folder / name).write_text((STATE.parent / name).read_text())
    amendment = {
        "id": AMENDMENT,
        "authorized_by": "Miguel",
        "evidence": EVIDENCE,
        "requested_on": now(),
        "config_sha256": digest(CONFIG),
        "kept_fold": KEPT,
        "cancelled_folds": cancelled,
        "dino_trainings": 1,
        "dino_epochs": 30,
        "completed_mobilenet_trainings": 5,
        "effective_total_trainings": 6,
        "effective_total_epochs": 180,
        "original_plan_epochs": 300,
        "source": "Kennedy Green",
        "training_recipe_changed": False,
        "selection_basis": "Keep the already-running first fold, not a performance-selected fold",
        "controller_source_sha256": digest(Path(__file__)),
        "scientific_decision": "PENDING",
    }
    for fid in cancelled:
        path = OUT / "models/dinov3" / fid
        path.mkdir()
        write(
            path / MARKER,
            {
                "amendment": AMENDMENT,
                "fold_id": fid,
                "status": "CANCELLED_NOT_TRAINED",
                "authorized_by": "Miguel",
                "evidence": EVIDENCE,
            },
        )
    write(folder / "amendment.json", amendment)
    gate["scope_amendment"] = amendment
    gate["effective_budget"] = {"mobilenet_trainings": 5, "dinov3_trainings": 1, "epochs": 180}
    gate["allowed_remaining_dino_folds"] = [KEPT]
    gate["next_action"] = (
        "Finish current Kennedy DINO epoch30 only. Later folds cancelled; boundary guard will stop the "
        "old loop. Read-only controller reviews matched Kennedy results after exit."
    )
    gate["launch_policy"]["automatic_next_model"] = False
    state["current_review_gate"]["required_action"] = gate["next_action"]
    state["current_review_gate"]["scope_amendment"] = amendment
    # Atomic replacement avoids exposing incomplete JSON to live batch guards.
    write(STATE, state)
    record(
        f"Owner scope changed: finish {KEPT} at epoch30; cancel the other four DINO folds. Original "
        f"recipe/config unchanged. Existing directory guards prevent later model loading. Expect a controlled "
        f"DETENIDO at the next-fold boundary. See {folder.name}/amendment.json."
    )
    logger.info(
        "APPLIED: DINO continues on Kennedy through epoch 30. The other four training runs are blocked. "
        "The current run will not restart or stop.",
        extra={"flush": True},
    )
    return amendment


def record(message):
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        p = STATE.parent / name
        p.write_text(
            f"## Owner-requested single DINO trial — {now()}\n\n{message}\nScientific decision PENDING; no "
            f"final-event access or automatic extra training.\n\n"
            + p.read_text()
        )


def verify_amendment():
    amendment = read(OUT / "single_dino_scope_20261007/amendment.json")
    require(
        amendment["id"] == AMENDMENT
        and amendment["kept_fold"] == KEPT
        and amendment["dino_epochs"] == 30
        and amendment["config_sha256"] == digest(CONFIG),
        "Amendment changed",
    )
    require(amendment["controller_source_sha256"] == digest(Path(__file__)), "Controller source changed")
    for fid in amendment["cancelled_folds"]:
        folder = OUT / "models/dinov3" / fid
        require(
            sorted(p.name for p in folder.iterdir()) == [MARKER],
            "A cancelled fold contains model/artifact work; review",
        )
        marker = read(folder / MARKER)
        require(
            marker["amendment"] == AMENDMENT
            and marker["fold_id"] == fid
            and marker["status"] == "CANCELLED_NOT_TRAINED",
            "Cancellation marker changed",
        )
    return amendment


def _write_completion(folder):
    """Save the completion receipt with digests of the reviewed DINO artifacts."""
    names = (
        "comparison.json",
        "resultado_es.md",
        "validation.json",
        "boundary_state.json",
        "prior_resultado_es.md",
        "prior_comparison.json",
    )
    write(
        folder / "complete.json",
        {
            "status": "COMPLETED_REDUCED_SCOPE",
            "completed_on": now(),
            "scientific_decision": "PENDING",
            "artifacts": {name: digest(folder / name) for name in names},
        },
    )


def review():
    """Caller holds execution.lock after the original worker exits."""
    amendment = verify_amendment()
    folder = OUT / "single_dino_scope_20261007"
    if (folder / "complete.json").exists():
        receipt = read(folder / "complete.json")
        for name, expected in receipt["artifacts"].items():
            require(digest(folder / name) == expected, "Completed reduced-scope review changed")
        return
    require(
        (OUT / "models/dinov3" / KEPT / "complete.json").exists(),
        "The kept DINO training is incomplete; preserve files, no retry/resume",
    )
    # The original five-fold loop must have stopped at its next-fold guard.
    require(
        "Partial/completed fold; do not overwrite or resume" in (OUT / "logs/all.log").read_text()[-4000:],
        "Unexpected stop; preserve for review",
    )
    from unittest.mock import patch
    import torch
    from uavdamage.experiments.hybrid import uav_hybrid_finetune as fine_tuning
    from uavdamage.experiments.hybrid.run_uav_hybrid_single import offline_execution
    def forbidden(*args, **kwargs):
        raise RuntimeError("No model construction or forward in scope review")

    with (
        patch.object(fine_tuning, "build_model", forbidden),
        patch.object(fine_tuning.hybrid, "load_segmenter", forbidden),
        patch.object(torch.nn.Module, "_call_impl", forbidden),
        offline_execution(),
    ):
        experiment_config = fine_tuning.load_config()
        registration = fine_tuning.registration_check(experiment_config)
        folds, targets, audit, _ = fine_tuning.data(experiment_config)
        fold = next(f for f in folds if f["info"]["fold_id"] == KEPT)
        fine_tuning.verify_cache(experiment_config, fold, targets)
        results = {
            "yolov8n": fine_tuning.hybrid.common.grouped_metrics(
                read(OUT / "folds" / KEPT / "reference_predictions.json"), experiment_config
            )
        }
        receipts = {"dino": digest(OUT / "models/dinov3" / KEPT / "complete.json")}
        for model in fine_tuning.MODELS:
            fine_tuning.verify_fold(experiment_config, model, fold, targets)
            results[model] = read(OUT / "models" / model / KEPT / "metrics.json")
        for f in folds:
            fine_tuning.verify_fold(experiment_config, "mobilenet", f, targets)
            receipts[f"mobilenet/{f['info']['fold_id']}"] = digest(
                OUT / "models/mobilenet" / f['info']['fold_id'] / "complete.json"
            )
        guards = {
            model: fine_tuning.hybrid.common.safeguards(results["yolov8n"], results[model], experiment_config)
            for model in fine_tuning.MODELS
        }
        comparison = {"effective_scope": "One paired Kennedy source fold, epoch30, seed17",
            "validation_targets": len(fold["val"]), "models": results, "guardrails_vs_yolo": guards,
            "scientific_decision": "PENDING", "whole_source_dino_aggregate": False,
            "selection_basis": amendment["selection_basis"], "all_mobile_results_preserved": True}
        write(folder / "comparison.json", comparison)
        lines = ["# Comparación con un entrenamiento de DINOv3", "",
            "Kennedy Green; semilla17; época30; entrenamiento completo. Misma fuente de validación en "
            "los tres sistemas.",
            "DINOv3: un entrenamiento. Los otros cuatro se cancelaron antes de cargar modelos. Los cinco "
            "de MobileNet se conservan.", "",
            "| Sistema | Macro F1 | F1 ponderado | Balanced accuracy | Recall grave | Graves omitidos |",
            "|---|---:|---:|---:|---:|---:|"]
        for name, value in results.items():
            m = value["pooled"]
            lines.append(
                f"| {name} | {m['macro_f1']:.4f} | {m['weighted_f1']:.4f} | {m['balanced_accuracy']:.4f} | "
                f"{m['combined_major_destroyed_recall']:.4f} | {m['severe_false_negatives']} |"
            )
        lines += ["", (
            "Decisión científica PENDING. Métricas completas, clases, confusión, calibración, IoU/Dice y "
            "controles en comparison.json."
        ),
            "Una fuente y una semilla; no conclusión sobre otros desastres. Laura sigue aislado.",
            "Se mantuvo el primer entrenamiento que ya estaba en marcha, sin selección por resultados. "
            "No se eligió otra época ni se cambió la receta.",
            "El aviso DETENIDO del lote original corresponde a la cancelación solicitada de las otras "
            "cuatro fuentes, revisada sin ejecutar modelos."]
        (folder / "resultado_es.md").write_text("\n".join(lines) + "\n")
        # Preserve original pooled comparison and report before updating its banner.
        (folder / "prior_resultado_es.md").write_text((OUT / "resultado_es.md").read_text())
        (folder / "prior_comparison.json").write_text((OUT / "comparison.json").read_text())
        banner = (
            "# Lote terminado con el alcance reducido solicitado\n\nDINOv3 completó un entrenamiento de30 "
            "épocas en Kennedy Green. Sus otras cuatro fuentes están canceladas.\nMobileNet conserva cinco "
            "entrenamientos completos.\n\nLa comparación válida usa Kennedy en YOLO, MobileNet y DINOv3: "
            "[informe](single_dino_scope_20261007/resultado_es.md).\nDecisión PENDING. El aviso DETENIDO fue "
            "el corte controlado del plan anterior.\n\n---\n\nInforme anterior del bloque de cinco fuentes:\n\n"
        )
        (OUT / "resultado_es.md").write_text(banner + (folder / "prior_resultado_es.md").read_text())
        write(
            folder / "validation.json",
            {
                "status": "PASS_COMPLETED_SINGLE_DINO_SCOPE",
                "source_weight_pins_verified": len(registration["sources"]),
                "input_reference_pins_verified": len(registration["input_reference_pins"]),
                "source_group_audit": audit,
                "model_construction_forwards": 0,
                "new_trainings": 0,
                "laura_asset_reads": 0,
                "completion_receipts": receipts,
            },
        )
    state = read(STATE)
    gate = state["hybrid_finetune_seed17"]
    write(folder / "boundary_state.json", state)
    gate["status"] = "COMPLETED_REDUCED_SCOPE_REVIEW_PENDING"
    gate["progress"]["dinov3"] = {"status": "COMPLETED_REDUCED_SCOPE", "fold": KEPT,
        "epochs": 30, "cancelled_folds": amendment["cancelled_folds"], "updated_on": now()}
    gate["scope_amendment"]["status"] = "COMPLETED_REDUCED_SCOPE"
    gate["batch_progress"] = {
        "status": "COMPLETED_REDUCED_SCOPE",
        "updated_on": now(),
        "original_five_dino_plan_completed": False,
    }
    gate["new_training_authorized"] = gate["new_inference_authorized"] = False
    gate["batch_authorization"]["authorized"] = False
    gate["next_action"] = "Review matched Kennedy report; no remaining DINO training or automatic experiment."
    state["status"] = "HYBRID_FINETUNE_COMPLETED_REDUCED_SCOPE_REVIEW_PENDING"
    state["current_candidate"]["status"] = state["current_review_gate"]["status"] = gate["status"]
    for key in ("new_training_authorized", "new_inference_authorized"):
        state["current_candidate"][key] = False
    state["current_review_gate"]["training_authorized"] = state["current_review_gate"]["new_inference_authorized"] = (
        False
    )
    state["current_review_gate"]["required_action"] = gate["next_action"]
    state["current_review_gate"]["batch_authorization"]["authorized"] = False
    write(STATE, state)
    write(OUT / "batch_status.json", gate["batch_progress"])
    write(OUT / "status.json", {"action": "dinov3", **gate["progress"]["dinov3"]})
    _write_completion(folder)
    record(
        "Single Kennedy DINO epoch30 complete and verified offline; four later DINO folds cancelled/not "
        "trained. Five MobileNet trainings preserved. Matched source comparison: "
        "single_dino_scope_20261007/resultado_es.md. Original DETENIDO was the controlled next-fold "
        "guard. Scope complete, decision PENDING; review results, no remaining scientific stage."
    )
    logger.info(
        "COMPLETE: one 30-epoch DINO run. Four others cancelled. Report: " + str(folder / "resultado_es.md"),
        extra={"flush": True},
    )


def watch():
    folder = OUT / "single_dino_scope_20261007"
    verify_amendment()
    with (folder / "controller.lock").open("a+") as own_lock:
        _platform.lock_exclusive(own_lock)
        write(
            folder / "controller_status.json",
            {"status": "WATCHING_CURRENT_TRAINING", "pid": os.getpid(), "started_on": now(), "kept_fold": KEPT},
        )
        try:
            while True:
                with execution_lock() as free:
                    if free:
                        review()
                        write(
                            folder / "controller_status.json",
                            {"status": "COMPLETED_REDUCED_SCOPE", "pid": os.getpid(), "updated_on": now()},
                        )
                        return
                time.sleep(2)
        except BaseException as exc:
            write(
                folder / "controller_status.json",
                {"status": "REVIEW_REQUIRED", "error": str(exc), "updated_on": now()},
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("apply", "watch", "review"))
    action = parser.parse_args().action
    if action == "apply": apply()
    elif action == "watch": watch()
    else:
        with execution_lock() as free:
            require(free, "Training is still running; no concurrent review")
            review()
