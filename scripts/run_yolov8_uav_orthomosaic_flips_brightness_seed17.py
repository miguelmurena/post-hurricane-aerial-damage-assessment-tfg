#!/usr/bin/env python3
"""Run five strict-source R160 flips plus mild brightness models within a five-hour window."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/local_context/yolov8_uav_orthomosaic_flips_brightness_seed17"
CONFIG = ROOT / "configs/yolov8_uav_orthomosaic_flips_brightness_seed17.json"
STATE = OUTPUT / "execution_state.json"
HARD_LIMIT_SECONDS = 18000
STOP_RESERVE_SECONDS = 30
TERMINATION_GRACE_SECONDS = 10


class BlockWindowEnd(TimeoutError):
    """A scheduling/deadline boundary, never an instruction to retrain."""


class Deadline:
    def __init__(self, expires_at, clock=time.time):
        self.expires_at, self.clock = expires_at, clock

    def remaining(self):
        return max(0., self.expires_at - self.clock())

    def check(self):
        if self.remaining() <= 0:
            raise BlockWindowEnd("Se ha alcanzado el límite de este bloque; no se iniciará trabajo adicional.")

    def can_start(self, seconds):
        return self.remaining() >= seconds


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def next_run_action(status, completion_exists):
    if completion_exists:
        if status not in {"TRAINING", "TRAINED", "EVALUATING", "COMPLETE"}:
            raise ValueError("Existe un entrenamiento completo sin estado registrado; se requiere revisión.")
        return "REUSE_TRAINING"
    if status != "NOT_STARTED":
        raise ValueError("Hay un entrenamiento iniciado sin finalización verificada. No se reanudará ni repetirá automáticamente; comparte el estado para revisarlo.")
    return "TRAIN"


def synchronize_local_state(state):
    path = ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
    current = json.loads(path.read_text())
    if current["current_review_gate"]["candidate"] != "Y8-UAV-ORTHO-FLIPS-BRIGHTNESS-S17":
        raise ValueError("Ha cambiado el candidato activo; no se sobreescribirá su estado.")
    statuses = list(state["runs"].values())
    trained = sum(s in {"TRAINED", "EVALUATING", "COMPLETE"} for s in statuses)
    evaluated = statuses.count("COMPLETE")
    current["status"] = "ORTHOMOSAIC_FLIPS_BRIGHTNESS_" + state["status"]
    current["current_candidate"]["current_run"] = state.get("active_fold")
    current["orthomosaic_flips_brightness_seed17"].update(
        status=state["status"], execution_state=str(STATE.relative_to(ROOT)),
        trainings_verified=trained, evaluations_verified=evaluated,
        scientific_runs_started=sum(s != "NOT_STARTED" for s in statuses),
        verified_scientific_epochs_completed=30*trained,
        remaining_not_started_runs=statuses.count("NOT_STARTED"),
        last_error=state.get("error"), scientific_decision="PENDING")
    current["current_review_gate"].update(
        status="ORTHOMOSAIC_FLIPS_BRIGHTNESS_" + state["status"],
        training_authorized=("NOT_STARTED" in statuses and "TRAINING" not in statuses)
                            or (state["status"] == "IN_PROGRESS" and "TRAINING" in statuses),
        required_action=("REVIEW_FIVE_SOURCE_HELD_OUT_FLIPS_BRIGHTNESS_RESULTS_NO_AUTOMATIC_NEXT_SEED_OR_CANDIDATE"
                         if state["status"] == "COMPLETE" else
                         "REVIEW_PARTIAL_TRAINING_NO_AUTOMATIC_RETRY" if "TRAINING" in statuses else
                         "RUN_SAME_FLIPS_BRIGHTNESS_COMMAND_TO_COMPLETE_ONLY_PENDING_AUTHORIZED_WORK"))
    current["current_review_gate"]["new_inference_authorized"] = evaluated < 5
    current["current_candidate"]["status"] = state["status"]
    current["current_candidate"]["new_training_authorized"] = current["current_review_gate"]["training_authorized"]
    current["current_candidate"]["new_inference_authorized"] = evaluated < 5
    consumed = all(s != "NOT_STARTED" for s in statuses)
    current["current_candidate"]["authorization_consumed"] = consumed
    current["current_review_gate"]["authorization_consumed"] = consumed
    current["orthomosaic_flips_brightness_seed17"]["scientific_training_authorization_consumed"] = consumed
    current["orthomosaic_flips_brightness_seed17"]["next_action"] = current["current_review_gate"]["required_action"]
    write_json(path, current)
    start, end = "<!-- ORTHOMOSAIC-FLIPS-BRIGHTNESS-STATUS:START -->", "<!-- ORTHOMOSAIC-FLIPS-BRIGHTNESS-STATUS:END -->"
    note = (f"{start}\nEstado: `{state['status']}`. Entrenamientos verificados: {trained}/5; "
            f"evaluaciones verificadas: {evaluated}/5.\n\n"
            "Este comando solo cubre los cinco R160 + flips + brillo seed17. Límite de cinco horas por invocación; "
            "se conservan los completados y no se reanuda/repite ningún entrenamiento parcial automáticamente. "
            "La continuación del bootstrap queda aplazada. No se inicia otro candidato. "
            "Regla primaria: recall binario de daños graves, macro F1 medio por fuente con floor -0,01 absoluto. "
            f"Estado detallado: `{STATE.relative_to(ROOT)}`.\n{end}")
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        document = path.parent / name
        original = document.read_text()
        if start not in original or end not in original:
            raise ValueError("Faltan los marcadores de continuidad de R160 + flips + brillo")
        before, rest = original.split(start, 1)
        _, after = rest.split(end, 1)
        document.write_text(before + note + after)


def write_progress(state):
    statuses = list(state["runs"].values())
    trained = sum(s in {"TRAINED", "EVALUATING", "COMPLETE"} for s in statuses)
    evaluated = statuses.count("COMPLETE")
    rows = ["# Estado del bloque R160 + flips + brillo", "",
            f"Estado: **{state['status']}**. Entrenamientos verificados: **{trained}/5**. Evaluaciones: **{evaluated}/5**.", "",
            "| Partición | Estado |", "|---|---|"]
    rows.extend(f"| {fid} | {status} |" for fid, status in state["runs"].items())
    rows.extend(["", "Los modelos completos se conservan. Este comando no empieza más candidatos ni semillas.", ""])
    if "TRAINING" in statuses:
        rows.append("Un entrenamiento empezó sin finalización verificada. Comparte este archivo para revisarlo; no se reintentará automáticamente.")
    elif state["status"] != "COMPLETE":
        rows.append("Puedes volver a lanzar el mismo comando para completar solo lo pendiente, con una nueva ventana máxima de cinco horas.")
    if state.get("error"):
        rows.extend(["", "Detalle: " + state["error"]])
    (OUTPUT / "estado_es.md").write_text("\n".join(rows) + "\n")


def execute(config, prep, audit, schedules, references, checked, deadline):
    from scripts import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
    if STATE.exists():
        state = rt.read_json(STATE)
        rt.require(state["config_sha256"] == rt.sha256(CONFIG), "Execution configuration changed")
    else:
        state = {"status": "READY", "config_sha256": rt.sha256(CONFIG),
                 "authorized_candidate_runs": 5, "authorized_control_runs": 0,
                 "runs": {f["fold_id"]: "NOT_STARTED" for f in prep["folds"]},
                 "external_accesses": 0, "final_event_source_reads": 0, "invocations": 0}
    rt.require(len(prep["folds"]) == 5 and set(state["runs"]) == set(schedules), "Registered run list changed")
    gate = rt.read_json(ROOT / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json")["current_review_gate"]
    rt.require(gate["candidate"] == config["experiment_id"], "Active authorization changed")
    if any(s == "NOT_STARTED" for s in state["runs"].values()):
        rt.require(gate["training_authorized"] is True, "Training authorization is not active")
    if any(s != "COMPLETE" for s in state["runs"].values()):
        rt.require(gate["new_inference_authorized"] is True, "Evaluation authorization is not active")
    state.update(status="IN_PROGRESS", invocations=state["invocations"]+1, active_fold=None)
    state.pop("error", None)

    def persist():
        write_json(STATE, state)
        synchronize_local_state(state)
        write_progress(state)

    try:
        persist()
        # Keep every run paired with its own held-out source and ordinary control.
        for index, fold in enumerate(prep["folds"], 1):
            deadline.check()
            fid = fold["fold_id"]
            resolved = rt.resolved_config(config, fold)
            output = rt.ROOT / resolved["output_root"]
            action = next_run_action(state["runs"][fid], (output / "training_complete.json").is_file())
            if action == "REUSE_TRAINING":
                rt.verify_training(resolved, schedules[fid])
                if state["runs"][fid] == "TRAINING":
                    state["runs"][fid] = "TRAINED"
                    persist()
                continue
            estimate = (references[fid]["training"]["timing"]["total_wall_minutes"]*60
                        * config["block_budget"]["training_admission_multiplier"]
                        + config["block_budget"]["training_admission_extra_seconds"])
            if not deadline.can_start(estimate):
                print("Queda poco tiempo para otro entrenamiento completo; evaluaré los modelos ya terminados.", flush=True)
                break
            state["active_fold"], state["runs"][fid] = fid, "TRAINING"
            persist()
            output.mkdir(parents=True, exist_ok=True)
            rt.write_json(output / "resolved_config.json", resolved)
            print(f"\nENTRENAMIENTO {index}/5 — {fold['held_out_source']}; quedan {deadline.remaining()/60:.1f} min en el bloque.", flush=True)
            rt.run_training(resolved, schedules[fid], references[fid], checked, deadline.check)
            state["runs"][fid] = "TRAINED"
            persist()
        for index, fold in enumerate(prep["folds"], 1):
            deadline.check()
            fid = fold["fold_id"]
            if state["runs"][fid] == "NOT_STARTED":
                continue
            if not deadline.can_start(config["block_budget"]["minimum_seconds_before_evaluation"]):
                raise BlockWindowEnd("Las evaluaciones pendientes quedan guardadas para la siguiente invocación.")
            resolved = rt.resolved_config(config, fold)
            training = rt.verify_training(resolved, schedules[fid])
            cached_only = state["runs"][fid] == "COMPLETE"
            state["active_fold"], state["runs"][fid] = fid, "EVALUATING"
            persist()
            print(f"\nEVALUACIÓN {index}/5 — época 30 y confianza 0,50.", flush=True)
            rt.evaluate_run(config, fold, resolved, training, cached_only=cached_only)
            state["runs"][fid] = "COMPLETE"
            persist()
        if not all(v == "COMPLETE" for v in state["runs"].values()):
            raise BlockWindowEnd("No cabían los cinco entrenamientos completos; se conservan los terminados.")
        if not deadline.can_start(config["block_budget"]["minimum_seconds_before_report"]):
            raise BlockWindowEnd("Entrenamientos y evaluaciones completos; falta generar el informe.")
        from scripts.report_yolov8_uav_orthomosaic_flips_brightness_seed17 import aggregate
        result = aggregate(config, prep, audit, schedules, references, deadline.check)
        state.update(status="COMPLETE", active_fold=None, actual_optimizer_updates=result["actual_optimizer_updates"],
                     scientific_epochs_completed=150, fixed_evaluations_completed=5,
                     pilot_screen=result["pilot_screen"], scientific_decision="PENDING")
        persist()
        print(f"\nCOMPLETADO: cinco entrenamientos y cinco evaluaciones de R160 + flips + brillo.\nInforme: {OUTPUT / 'resultado_es.md'}\nNo se iniciarán otros candidatos ni semillas.", flush=True)
        return 0
    except BlockWindowEnd as exc:
        state.update(status="PAUSED_BUDGET", error=str(exc))
        persist()
        print(f"\nBLOQUE PAUSADO POR TIEMPO. Estado: {OUTPUT / 'estado_es.md'}", flush=True)
        return 75
    except BaseException as exc:
        state.update(status="STOPPED", error=f"{type(exc).__name__}: {exc}")
        persist()
        raise


def terminate_process_group(process, grace_seconds):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


def supervise(command, env, seconds=HARD_LIMIT_SECONDS, grace_seconds=TERMINATION_GRACE_SECONDS):
    """Bound the complete child process group, including slow native operations."""
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=ROOT, env=env, start_new_session=True)
    try:
        return process.wait(timeout=max(.01, seconds - STOP_RESERVE_SECONDS - (time.monotonic()-started)))
    except subprocess.TimeoutExpired:
        terminate_process_group(process, grace_seconds)
        return 75
    except BaseException:
        terminate_process_group(process, grace_seconds)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip() != "miguel/uav-preprocessing":
        raise SystemExit("La rama activa no es miguel/uav-preprocessing. No se ha cambiado de rama.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.worker:
        expires = float(os.environ.get("UAV_FLIPS_BRIGHTNESS_BLOCK_DEADLINE", "0"))
        if not 0 < expires-time.time() <= HARD_LIMIT_SECONDS:
            raise SystemExit("El trabajador necesita el supervisor con límite de cinco horas.")
        deadline = Deadline(expires)
        signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(BlockWindowEnd("Límite del supervisor alcanzado.")))
        from scripts import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
        deadline.check()
        config = rt.read_json(CONFIG)
        prep, audit, schedules, references, checked = rt.preflight(config, deadline.check)
        return execute(config, prep, audit, schedules, references, checked, deadline)
    with (OUTPUT / "execution.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Este experimento ya se está ejecutando en otra terminal.")
        if not args.execute:
            from scripts import yolov8_uav_orthomosaic_flips_brightness_runtime as rt
            rt.preflight(rt.read_json(CONFIG))
            print("PASS: preflight de R160 + flips + brillo; cero modelos, entrenamientos o inferencias nuevos.", flush=True)
            return 0
        started = time.time()
        env = dict(os.environ, UAV_FLIPS_BRIGHTNESS_BLOCK_DEADLINE=str(started + HARD_LIMIT_SECONDS-STOP_RESERVE_SECONDS))
        try:
            result = supervise([sys.executable, "-m", "scripts.run_yolov8_uav_orthomosaic_flips_brightness_seed17", "--worker"], env)
        except KeyboardInterrupt:
            result = 130
        write_json(OUTPUT / "last_invocation.json", {"started_at_unix": started, "elapsed_seconds": time.time()-started,
                   "maximum_wall_seconds": HARD_LIMIT_SECONDS, "exit_code": result, "next_block_started": False})
        if result != 0 and STATE.exists():
            state = json.loads(STATE.read_text())
            if state["status"] == "IN_PROGRESS":
                state.update(status="PAUSED_BUDGET" if result == 75 else "STOPPED",
                             error="El supervisor detuvo el proceso. Se conservan sus artefactos; los entrenamientos parciales no se reintentan.")
                write_json(STATE, state)
                synchronize_local_state(state)
                write_progress(state)
            print(f"Consulta lo completado y pendiente: {OUTPUT / 'estado_es.md'}", flush=True)
        elif result != 0:
            (OUTPUT / "estado_es.md").write_text("# R160 + flips + brillo sin iniciar\n\nLas comprobaciones previas no terminaron. No se inició ningún entrenamiento. Revisa el registro de la terminal.\n")
            print(f"No se inició entrenamiento. Estado: {OUTPUT / 'estado_es.md'}", flush=True)
        return result


if __name__ == "__main__":
    raise SystemExit(main())
