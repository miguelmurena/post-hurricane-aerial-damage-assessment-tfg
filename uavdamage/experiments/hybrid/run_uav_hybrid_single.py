"""Named manual stages start directly; completed/partial results remain protected."""
from __future__ import annotations

import argparse
import fcntl
import signal
import sys
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

from uavdamage.experiments.hybrid import uav_hybrid_single as experiment


def now():
    return datetime.now(ZoneInfo("Europe/Madrid")).isoformat()


@contextmanager
def exclusive_lock():
    experiment.OUT.mkdir(parents=True, exist_ok=True)
    with (experiment.OUT / "execution.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Ya hay una etapa híbrida en marcha. Espera a que termine.") from None
        yield


@contextmanager
def offline_execution():
    from unittest.mock import patch
    def denied(*args, **kwargs):
        raise RuntimeError("El experimento solo usa archivos locales; acceso externo bloqueado.")
    with patch("requests.sessions.Session.request", denied), patch("urllib.request.urlopen", denied), \
            patch("socket.create_connection", denied):
        yield


def state_gate(c, action):
    state = experiment.read_json(experiment.STATE)
    gate = state.get("hybrid_single_seed17", {})
    experiment.require(state["current_candidate"]["candidate_id"] == c["experiment_id"]
                       and gate.get("preparation_authorized") is True, "Este experimento no es el bloque preparado actual.")
    experiment.require(gate.get("final_event_access_authorized") is False
                       and gate.get("assistant_scientific_execution_authorized") is False, "Manual/final-event guard changed")
    experiment.require(gate.get("status") not in ("PARTIAL_REQUIRES_REVIEW", "RUNNING_MANUAL"),
                       "Una etapa quedó parcial o sigue activa. Revisa antes de continuar.")
    experiment.require(action not in gate.get("consumed_stages", []), "Esta etapa ya consumió su autorización.")
    experiment.require(not (experiment.OUT / action.replace("segment", "segmentation")).exists(),
                       "Hay archivos parciales; no se sobrescriben ni se reanuda automáticamente.")
    return state


def command_launch_policy(c, state):
    """Miguel's explicit preference supersedes the original typed-consent UI."""
    policy = state["hybrid_single_seed17"].get("launch_policy", {})
    experiment.require(policy.get("mode") == "MANUAL_COMMAND_NO_CONFIRMATION"
                       and policy.get("confirmation_required") is False
                       and policy.get("config_sha256") == experiment.sha256(experiment.CONFIG),
                       "El modo de inicio directo no corresponde a este experimento preparado.")
    return policy


def record_launch(c, action):
    state = state_gate(c, action)
    policy = command_launch_policy(c, state)
    if action == "segment":
        description = ("Se usará el checkpoint local YOLOv8n-seg de época30/semilla17 para predecir exactamente "
                       "3.242 recortes de desarrollo (2.254 TRAIN y 988 VALIDATION). No se entrena YOLO. "
                       "Se guardarán máscaras/propuestas locales para ambos clasificadores y se comprobará "
                       "que reproduce el control histórico. Tiempo aún no medido.")
    else:
        description = (f"Se extraerán representaciones con {c['models'][action]['display_name']} congelado, "
                       "sobre las propuestas YOLO ya guardadas. Se entrenará una única capa lineal durante "
                       "30 épocas/semilla17 y se evaluarán los mismos 988 edificios, incluyendo omisiones. "
                       "Tiempo aún no medido. No se ajusta el encoder ni se ejecuta el otro clasificador.")
    print(description + "\nInicio directo mediante este comando, sin confirmación adicional.\n"
          "No descarga, instala ni envía imágenes; Hurricane Laura permanece aislado.", flush=True)
    experiment.require(not (experiment.OUT / f"consent_{action}.json").exists(),
                       "Ya existe un registro de inicio; se conserva para revisar antes de repetir.")
    experiment.write_json(experiment.OUT / f"consent_{action}.json", {
        "action": action, "authorization_method": "MANUAL_COMMAND_NO_CONFIRMATION",
        "authorization_evidence": policy["authorization_evidence"], "authorized_by": policy["authorized_by"],
        "authorized_on": policy["authorized_on"], "launched_on": now(),
        "config_sha256": experiment.sha256(experiment.CONFIG), "scope": description,
        "downloads": False, "installations": False, "final_event": False, "assistant_execution": False})


def reviewed_retry_check(c):
    """Only the separately reviewed second failure with no saved masks is eligible."""
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_single_seed17"]
    experiment.require(state["current_candidate"]["candidate_id"] == c["experiment_id"]
                       and gate["status"] == "PARTIAL_REQUIRES_REVIEW"
                       and gate.get("consumed_stages") == ["segment"], "El estado no corresponde al fallo de rutas revisado.")
    experiment.require(gate.get("final_event_access_authorized") is False
                       and gate.get("assistant_scientific_execution_authorized") is False, "Scope guard changed")
    review_path = experiment.OUT / "source_path_failure_review.json"
    experiment.require(gate.get("segmentation_retry_review_sha256") == experiment.sha256(review_path),
                       "La revisión de este intento no coincide con el estado local.")
    review = experiment.read_json(review_path)
    experiment.require(review["status"] == "FIX_VERIFIED_NO_SAVED_MASKS_PENDING_RETRY_CONSENT"
                       and review["cause_id"] == "ULTRALYTICS_LIST_SOURCE_LOSES_PATHS"
                       and review["saved_masks"] == review["scientific_training_epochs"] == 0
                       and review["uav_inference_attempted"] is True
                       and review["config_sha256"] == experiment.sha256(experiment.CONFIG), "Falta la revisión concreta de este fallo.")
    experiment.require(review["registration_sha256"] == experiment.sha256(experiment.OUT / "registration.json"),
                       "La reparación registrada cambió después de la revisión.")
    folder = experiment.OUT / "segmentation"
    experiment.require(folder.is_dir() and not list(folder.iterdir()), "Hay resultados científicos parciales; este permiso no permite repetirlos.")
    experiment.require(not any((experiment.OUT / name).exists() for name in experiment.MODELS), "Ya hay un clasificador; revisa antes de continuar.")
    for name, digest in review["failure_artifacts"].items():
        experiment.require(experiment.sha256(experiment.OUT / name) == digest, "El intento fallido cambió desde su revisión.")
    for name, digest in review["prior_attempt_artifacts"].items():
        experiment.require(experiment.sha256(experiment.OUT / name) == digest, "El historial del primer intento cambió.")
    experiment.require(not (experiment.OUT / "failed_attempts/segment_source_path_failure_20261006").exists(),
                       "El permiso de recuperación ya fue consumido; otra interrupción necesita su propia revisión.")
    return state, review


def authorize_reviewed_retry(c):
    """A reviewed named command preserves failed evidence; no typed confirmation."""
    state, review = reviewed_retry_check(c)
    policy = command_launch_policy(c, state)
    print("El segundo intento ejecutó YOLO, pero perdió las rutas y no guardó máscaras ni entrenó.\n"
          "La entrada está corregida y probada con imágenes artificiales: rutas completas y lotes de 16.\n"
          "Se conservarán ambos intentos; este fallo se archivará sin borrar archivos.\n"
          "Este comando inicia un único nuevo intento: el mismo YOLO local y los mismos 3.242 recortes.\n"
          "Sin entrenamiento YOLO, descarga, instalación, otro modelo o acceso a Laura.\n"
          "Inicio directo del intento ya revisado, sin confirmación adicional.", flush=True)
    # Recheck reviewed evidence immediately before any mutation.
    state, review = reviewed_retry_check(c)
    archive = experiment.OUT / "failed_attempts/segment_source_path_failure_20261006"
    archive.mkdir(parents=True)
    experiment.write_json(archive / "state_at_failure.json", state)
    experiment.write_json(archive / "failure_review.json", review)
    for name in ("segmentation", "consent_segment.json", "status.json", "logs/segment.log"):
        source = experiment.OUT / name
        destination = archive / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
    receipt = {"action": "retry-segment", "authorization_method": "MANUAL_COMMAND_NO_CONFIRMATION",
               "authorization_evidence": policy["authorization_evidence"], "authorized_by": policy["authorized_by"],
               "authorized_on": policy["authorized_on"], "launched_on": now(),
               "config_sha256": experiment.sha256(experiment.CONFIG), "original_failure_preserved": str(archive),
               "review_sha256": experiment.sha256(experiment.OUT / "source_path_failure_review.json"),
               "inference_cases": 3242, "new_yolo_trainings": 0, "assistant_execution": False,
               "downloads": False, "installations": False, "final_event": False}
    experiment.write_json(experiment.OUT / "consent_segment.json", receipt)
    gate = state["hybrid_single_seed17"]
    gate.setdefault("failed_attempts", []).append({"action": "segment", "archive": str(archive),
        "uav_inference_attempted": True, "inference_cases_verified": None,
        "saved_masks": 0, "scientific_training_epochs": 0})
    gate["consumed_stages"] = []
    gate["status"] = "RETRY_MANUALLY_AUTHORIZED"
    gate["source_path_retry_authorization"] = {**receipt, "consumed": True}
    experiment.write_json(experiment.STATE, state)


def progress(action, status):
    state = experiment.read_json(experiment.STATE)
    gate = state["hybrid_single_seed17"]
    value = {"action": action, "status": status, "updated_on": now()}
    gate.setdefault("progress", {})[action] = value
    if status == "STARTED":
        gate.setdefault("consumed_stages", []).append(action)
        gate["status"] = "RUNNING_MANUAL"
        state["current_candidate"].update(status="RUNNING_MANUAL", current_run=action)
    elif status == "COMPLETED":
        gate["status"] = "COMPLETED_REVIEW_PENDING" if all(
            gate["progress"].get(k, {}).get("status") == "COMPLETED" for k in ("segment", *experiment.MODELS)) else "PREPARED_REMAINING_STAGES"
        state["current_candidate"].update(status=gate["status"], current_run=None)
    else:
        gate["status"] = "PARTIAL_REQUIRES_REVIEW"
        state["current_candidate"].update(status="PARTIAL_REQUIRES_REVIEW", current_run=None)
    gate.update(new_training_authorized=False, new_inference_authorized=False,
                authorized_new_runs=0, authorized_blocks=[], scientific_decision="PENDING")
    gate["next_action_requiring_consent"] = "Review partial stage before retry/resume/another stage; no typed confirmation after review." if status == "PARTIAL_REQUIRES_REVIEW" else "Run each remaining prepared stage by its named command without confirmation; review its result before the next stage. Extra scope remains separately controlled."
    state["status"] = "HYBRID_SINGLE_" + gate["status"]
    state["current_review_gate"].update(status=gate["status"], training_authorized=False,
                                       new_inference_authorized=False, authorized_blocks=[], authorized_new_runs=0,
                                       required_action=gate["next_action_requiring_consent"])
    experiment.write_json(experiment.STATE, state)
    experiment.write_json(experiment.OUT / "status.json", value)
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        path = experiment.ROOT / "outputs/local_context" / name
        note = (f"## Hybrid manual progress — {now()}\n\n"
                f"Stage {action}: {status}. Scientific decision PENDING. No automatic next stage.\n"
                f"See uav_hybrid_single_kennedy_seed17/status.json and hybrid_single_seed17 in candidate state.\n"
                f"Next: {gate['next_action_requiring_consent']}\n\n")
        path.write_text(note + path.read_text())


def terminate(signum, frame):
    raise KeyboardInterrupt("Interrumpido; conserva los archivos para revisar.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="YOLOv8 → MobileNet / DINOv3, una fuente y una semilla.")
    parser.add_argument("action", choices=["prepare", "segment", "retry-segment", *experiment.MODELS, "compare", "verify"])
    args = parser.parse_args(argv)
    c = experiment.load_config()
    experiment.shared.metrics.branch_check()
    with exclusive_lock(), offline_execution():
        if args.action == "prepare":
            experiment.prepare(c)
            return
        experiment.registration_check(c)
        _, fold, targets, _, _ = experiment.data(c)
        if args.action in ("compare", "verify"):
            if (experiment.OUT / "segmentation/complete.json").exists():
                experiment.verify_segmentation(c, fold, targets)
            report = experiment.comparison(c, fold, targets)
            print(f"REVISIÓN OFFLINE; ningún modelo ejecutado. Informe: {report}")
            return
        action = "segment" if args.action == "retry-segment" else args.action
        folder = experiment.OUT / ("segmentation" if action == "segment" else action)
        if (folder / "complete.json").exists():
            experiment.verify_segmentation(c, fold, targets)
            if action != "segment":
                experiment.verify_classifier(c, action, fold, targets)
            print("RESULTADO COMPLETO VERIFICADO. No se repite esta etapa.")
            return
        associations = None
        if action in experiment.MODELS:
            associations = experiment.verify_segmentation(c, fold, targets)
        if args.action == "retry-segment":
            authorize_reviewed_retry(c)
        else:
            record_launch(c, action)
        logs = experiment.OUT / "logs"
        logs.mkdir(exist_ok=True)
        from uavdamage.experiments.classification.run_uav_pretrained_model_screen import Tee
        with (logs / f"{action}.log").open("x") as log:
            previous = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
            try:
                if action == "segment":
                    experiment.segment(c, fold, targets, progress)
                else:
                    experiment.classifier(c, action, fold, targets, associations, progress)
                report = experiment.comparison(c, fold, targets)
            except BaseException as exc:
                log.write(f"\nDETENIDO: {type(exc).__name__}: {exc}\n")
                log.flush()
                progress(action, "PARTIAL_REQUIRES_REVIEW")
                raise
            finally:
                sys.stdout, sys.stderr = previous
        print(f"TERMINADO: {args.action}. Informe: {report}\nRevisa el resultado antes de ejecutar otra etapa.")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"DETENIDO: {exc}\nConserva los archivos. No repitas/reanudes una etapa parcial sin revisión.", file=sys.stderr)
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
