"""Scheduling, local progress and process supervision for the five-fold seed-17 pilots."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from types import ModuleType
from typing import Callable

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage._paths import ROOT

logger = get_logger(__name__)


@dataclass(frozen=True)
class Pilot:
    """Identify a registered treatment independently of its mutable run configuration."""

    name: str
    label: str
    condition: str
    completion_marker: str

    @property
    def experiment_id(self):
        """Return the registered experiment identifier for the selected treatment."""
        if self.name == "bootstrap":
            return "Y8-UAV-BOOTSTRAP-PILOT-S17"
        return f"Y8-UAV-ORTHO-{self.name.upper().replace('_', '-')}-S17"

    @property
    def stem(self):
        """Return the file stem shared by the configuration and run directory."""
        if self.name == "bootstrap":
            return "yolov8_uav_bootstrap_pilot_seed17"
        return f"yolov8_uav_orthomosaic_{self.name}_seed17"

    @property
    def output(self):
        """Locate the pilot's local artifacts under the repository root."""
        return ROOT / "outputs/local_context" / self.stem

    @property
    def config_path(self):
        """Locate the execution configuration, including the bootstrap-specific suffix."""
        suffix = "_execution" if self.name == "bootstrap" else ""
        return ROOT / "configs" / f"{self.stem}{suffix}.json"

    @property
    def title(self):
        """Return the display title used in Spanish progress reports."""
        return "Piloto" if self.name == "bootstrap" else f"R160 + {self.label}"

    @property
    def console_label(self):
        """Use English in the terminal while retaining Spanish report labels."""
        return {"shadow": "shadows", "flips_brightness": "flips + brightness"}.get(self.name, self.name)

    @property
    def scope(self):
        """Describe the current pilot in English for terminal output."""
        return "for the pilot" if self.name == "bootstrap" else f"for R160 + {self.console_label}"

    @property
    def next_runs(self):
        """Name the work excluded from this invocation for the completion message."""
        return "the other twenty runs" if self.name == "bootstrap" else "other candidates or seeds"

    @property
    def pending(self):
        """Name the deferred work in the Spanish status file."""
        return "los otros veinte entrenamientos" if self.name == "bootstrap" else "otros candidatos ni semillas"


FLIPS = Pilot("flips", "flips", "flips_hv", "<!-- ORTHO-FLIPS-S17-COMPLETE-2026-09-13 -->")
SHADOW = Pilot("shadow", "sombras", "shadow10_25", "<!-- ORTHO-SHADOW-S17-COMPLETE-2026-09-27 -->")

BRIGHTNESS = Pilot("flips_brightness", "flips + brillo", "flips_brightness",
                   "<!-- ORTHO-FLIPS-BRIGHTNESS-S17-COMPLETE-2026-09-28 -->")
BOOTSTRAP = Pilot("bootstrap", "bootstrap", "stratified_bootstrap",
                  "<!-- BOOTSTRAP-PILOT-S17-COMPLETE-2026-09-11 -->")

HARD_LIMIT_SECONDS = 18000
STOP_RESERVE_SECONDS = 30
TERMINATION_GRACE_SECONDS = 10


class BlockWindowEnd(TimeoutError):
    """A scheduling/deadline boundary, never an instruction to retrain."""


class Deadline:
    def __init__(self, expires_at, clock=time.time):
        """Store the absolute deadline and the clock used to measure remaining time."""
        self.expires_at, self.clock = expires_at, clock

    def remaining(self):
        """Return the time left in seconds according to the injected clock."""
        return max(0., self.expires_at - self.clock())

    def check(self):
        """Raise BlockWindowEnd when the current invocation runs out of time."""
        if self.remaining() <= 0:
            raise BlockWindowEnd("Block time limit reached. No additional work will start.")

    def can_start(self, seconds):
        """Check whether the estimated duration fits in the remaining window."""
        return self.remaining() >= seconds


def write_json(path, payload):
    """Write a temporary JSON file and replace the destination only after the write succeeds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def next_run_action(status, completion_exists):
    """Reuse a completed run or start a fresh one. Reject ambiguous partial runs."""
    if completion_exists:
        if status not in {"TRAINING", "TRAINED", "EVALUATING", "COMPLETE"}:
            raise ValueError("Completed training found without a state record. Review required.")
        return "REUSE_TRAINING"
    if status != "NOT_STARTED":
        raise ValueError(
            "Training started without verified completion. No automatic resume or retry. Share the status for review."
        )
    return "TRAIN"


def configure_offline(output):
    """Set local cache paths before any import that initializes Ultralytics."""
    settings = output / "runtime_settings"
    settings.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="false",
        YOLO_CONFIG_DIR=str(settings),
        MPLCONFIGDIR=str(output / "matplotlib_cache"),
    )


def synchronize_local_state(pilot, root, state_path, state, *, update_handoff=None):
    """Update only the active pilot's handoff and its delimited progress notes."""
    key = pilot.name.upper()
    prefix = "BOOTSTRAP_PILOT" if pilot == BOOTSTRAP else f"ORTHOMOSAIC_{key}"
    status = f"{prefix}_{state['status']}"
    path = root / "outputs/local_context/yolov8_uav_phase11_individual_candidate_state.json"
    current = json.loads(path.read_text())
    if current["current_review_gate"]["candidate"] != pilot.experiment_id:
        raise ValueError("The active candidate changed. Its state will not be overwritten.")
    statuses = list(state["runs"].values())
    trained = sum(s in {"TRAINED", "EVALUATING", "COMPLETE"} for s in statuses)
    evaluated = statuses.count("COMPLETE")
    current["status"] = status
    current["current_candidate"]["current_run"] = state.get("active_fold")
    if pilot == BOOTSTRAP:
        progress = current["stratified_bootstrap"]["pilot"]
        review = "REVIEW_PILOT_AND_PREPARE_NEXT_SEPARATELY_LAUNCHED_BLOCK_OF_ACCEPTED_25_RUN_PLAN"
        command = "PILOT"
    else:
        progress = current[f"orthomosaic_{pilot.name}_seed17"]
        # Shadow and flips share the historical FLIPS action identifiers.
        command = "FLIPS_BRIGHTNESS" if pilot == BRIGHTNESS else "FLIPS"
        review = f"REVIEW_FIVE_SOURCE_HELD_OUT_{command}_RESULTS_NO_AUTOMATIC_NEXT_SEED_OR_CANDIDATE"
    progress.update(
        status=state["status"], execution_state=state_path.relative_to(root).as_posix(),
        trainings_verified=trained, evaluations_verified=evaluated,
        scientific_runs_started=sum(s != "NOT_STARTED" for s in statuses),
        verified_scientific_epochs_completed=30*trained,
        remaining_not_started_runs=statuses.count("NOT_STARTED"),
        last_error=state.get("error"), scientific_decision="PENDING")
    current["current_review_gate"].update(
        status=status,
        training_authorized=("NOT_STARTED" in statuses and "TRAINING" not in statuses)
                            or (state["status"] == "IN_PROGRESS" and "TRAINING" in statuses),
        required_action=(review
                         if state["status"] == "COMPLETE" else
                         "REVIEW_PARTIAL_TRAINING_NO_AUTOMATIC_RETRY" if "TRAINING" in statuses else
                         f"RUN_SAME_{command}_COMMAND_TO_COMPLETE_ONLY_PENDING_AUTHORIZED_WORK"))
    consumed = all(s != "NOT_STARTED" for s in statuses)
    if pilot != BOOTSTRAP:
        current["current_review_gate"]["new_inference_authorized"] = evaluated < 5
        current["current_candidate"]["authorization_consumed"] = consumed
    if update_handoff:
        update_handoff(current, progress, statuses)
    write_json(path, current)
    marker = prefix.replace("_", "-")
    subject = "bootstrap" if pilot == BOOTSTRAP else pilot.title
    continuation = ("Los otros veinte entrenamientos del plan se lanzarán en bloques separados. "
                    if pilot == BOOTSTRAP else
                    "La continuación del bootstrap queda aplazada. No se inicia otro candidato. ")
    start = f"<!-- {marker}-STATUS:START -->"
    end = f"<!-- {marker}-STATUS:END -->"
    note = (f"{start}\nEstado: `{state['status']}`. Entrenamientos verificados: {trained}/5; "
            f"evaluaciones verificadas: {evaluated}/5.\n\n"
            f"Este comando solo cubre los cinco {subject} seed17. Límite de cinco horas por invocación; "
            "se conservan los completados y no se reanuda/repite ningún entrenamiento parcial automáticamente. "
            f"{continuation}"
            "Regla primaria: recall binario de daños graves, macro F1 medio por fuente con floor -0,01 absoluto. "
            f"Estado detallado: `{state_path.relative_to(root)}`.\n{end}")
    for name in ("yolov8_uav_execution_plan.md", "yolov8_uav_phase11_individual_candidate_workflow.md"):
        document = path.parent / name
        original = document.read_text()
        if start not in original or end not in original:
            raise ValueError(f"Missing continuity markers {pilot.scope}")
        before, rest = original.split(start, 1)
        _, after = rest.split(end, 1)
        document.write_text(before + note + after)


def update_candidate_permissions(current, progress):
    """Copy the progress status and current review permissions into the candidate record."""
    gate = current["current_review_gate"]
    current["current_candidate"].update(
        status=progress["status"],
        new_training_authorized=gate["training_authorized"],
        new_inference_authorized=gate["new_inference_authorized"],
    )


def write_progress(pilot, output, state):
    """Write the Spanish progress report from the saved fold states without starting a run."""
    statuses = list(state["runs"].values())
    trained = sum(s in {"TRAINED", "EVALUATING", "COMPLETE"} for s in statuses)
    evaluated = statuses.count("COMPLETE")
    block = "primer bloque bootstrap" if pilot == BOOTSTRAP else f"bloque {pilot.title}"
    rows = [
        f"# Estado del {block}",
        "",
        f"Estado: **{state['status']}**. Entrenamientos verificados: **{trained}/5**. Evaluaciones: **{evaluated}/5**.",
        "",
        "| Partición | Estado |",
        "|---|---|",
    ]
    rows.extend(f"| {fid} | {status} |" for fid, status in state["runs"].items())
    pending = pilot.pending if pilot == BOOTSTRAP else "más candidatos ni semillas"
    rows.extend(["", f"Los modelos completos se conservan. Este comando no empieza {pending}.", ""])
    if "TRAINING" in statuses:
        rows.append(
            "Un entrenamiento empezó sin finalización verificada. Comparte este archivo para revisarlo; "
            "no se reintentará automáticamente."
        )
    elif state["status"] != "COMPLETE":
        rows.append(
            "Puedes volver a lanzar el mismo comando para completar solo lo pendiente, con una nueva "
            "ventana máxima de cinco horas."
        )
    if state.get("error"):
        rows.extend(["", "Detalle: " + state["error"]])
    (output / "estado_es.md").write_text("\n".join(rows) + "\n")


def execute(config, prep, audit, schedules, references, checked, deadline, *,
            pilot, rt, aggregate, state_path, config_path, save_state, check_authorization=None):
    """Finish verified folds within one time budget, preserving each transition."""
    if state_path.exists():
        state = rt.read_json(state_path)
        rt.require(state["config_sha256"] == rt.sha256(config_path), "Execution configuration changed")
    else:
        state = {"status": "READY", "config_sha256": rt.sha256(config_path),
                 "authorized_candidate_runs": 5, "authorized_control_runs": 0,
                 "runs": {f["fold_id"]: "NOT_STARTED" for f in prep["folds"]},
                 "external_accesses": 0, "final_event_source_reads": 0, "invocations": 0}
    rt.require(len(prep["folds"]) == 5 and set(state["runs"]) == set(schedules), "Registered run list changed")
    if check_authorization is not None:
        check_authorization(rt, config, state)
    state.update(status="IN_PROGRESS", invocations=state["invocations"]+1, active_fold=None)
    state.pop("error", None)

    def persist():
        """Save the current fold states through the pilot's persistence callback."""
        save_state(state)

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
                logger.info("Too little time for another full run. Evaluating completed models.", extra={"flush": True})
                break
            state["active_fold"], state["runs"][fid] = fid, "TRAINING"
            persist()
            output.mkdir(parents=True, exist_ok=True)
            rt.write_json(output / "resolved_config.json", resolved)
            logger.info(
                f"\nTRAINING {index}/5 — {fold['held_out_source']}. {deadline.remaining() / 60:.1f} minutes "
                f"left in this block.",
                extra={"flush": True},
            )
            rt.run_training(resolved, schedules[fid], references[fid], checked, deadline.check)
            state["runs"][fid] = "TRAINED"
            persist()
        for index, fold in enumerate(prep["folds"], 1):
            deadline.check()
            fid = fold["fold_id"]
            if state["runs"][fid] == "NOT_STARTED":
                continue
            if not deadline.can_start(config["block_budget"]["minimum_seconds_before_evaluation"]):
                raise BlockWindowEnd("Pending evaluations saved for the next invocation.")
            resolved = rt.resolved_config(config, fold)
            training = rt.verify_training(resolved, schedules[fid])
            cached_only = state["runs"][fid] == "COMPLETE"
            state["active_fold"], state["runs"][fid] = fid, "EVALUATING"
            persist()
            logger.info(f"\nEVALUATION {index}/5 — epoch 30, confidence 0.50.", extra={"flush": True})
            rt.evaluate_run(config, fold, resolved, training, cached_only=cached_only)
            state["runs"][fid] = "COMPLETE"
            persist()
        if not all(v == "COMPLETE" for v in state["runs"].values()):
            raise BlockWindowEnd("Not enough time for all five runs. Completed runs are preserved.")
        if not deadline.can_start(config["block_budget"]["minimum_seconds_before_report"]):
            raise BlockWindowEnd("Training and evaluation complete. Report generation pending.")
        result = aggregate(config, prep, audit, schedules, references, deadline.check)
        state.update(status="COMPLETE", active_fold=None, actual_optimizer_updates=result["actual_optimizer_updates"],
                     scientific_epochs_completed=150, fixed_evaluations_completed=5,
                     pilot_screen=result["pilot_screen"], scientific_decision="PENDING")
        persist()
        logger.info(
            f"\nCOMPLETE: five training runs and five evaluations {pilot.scope}."
            f"\nReport: {state_path.parent / 'resultado_es.md'}"
            f"\nThis command will not start {pilot.next_runs}.",
            extra={"flush": True},
        )
        return 0
    except BlockWindowEnd as exc:
        state.update(status="PAUSED_BUDGET", error=str(exc))
        persist()
        logger.info(
            f"\nBLOCK PAUSED AT TIME LIMIT. Status: {state_path.parent / 'estado_es.md'}", extra={"flush": True}
        )
        return 75
    except BaseException as exc:
        state.update(status="STOPPED", error=f"{type(exc).__name__}: {exc}")
        persist()
        raise


def terminate_process_group(process, grace_seconds):
    """Request termination and allow the process group a grace period before escalation."""
    if process.poll() is not None:
        return
    try:
        _platform.signal_group(process)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            _platform.signal_group(process, True)
        except ProcessLookupError:
            pass
        process.wait(timeout=2)


def supervise(command, env, seconds=HARD_LIMIT_SECONDS, grace_seconds=TERMINATION_GRACE_SECONDS):
    """Bound the complete child process group, including slow native operations."""
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=ROOT, env=env, **_platform.process_group_options())
    try:
        return process.wait(timeout=max(.01, seconds - STOP_RESERVE_SECONDS - (time.monotonic()-started)))
    except subprocess.TimeoutExpired:
        terminate_process_group(process, grace_seconds)
        return 75
    except BaseException:
        terminate_process_group(process, grace_seconds)
        raise


def main(pilot, description, load_runtime, execute, save_state):
    """Acquire the pilot lock and supervise at most one explicitly requested block."""

    output = pilot.output
    config_path = pilot.config_path
    state_path = output / "execution_state.json"
    deadline_key = f"UAV_{pilot.name.upper()}_BLOCK_DEADLINE"
    parser = argparse.ArgumentParser(description=description)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        != "miguel/uav-preprocessing"
    ):
        raise SystemExit("The active branch is not miguel/uav-preprocessing. No branch change made.")
    output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        expires = float(os.environ.get(deadline_key, "0"))
        if not 0 < expires - time.time() <= HARD_LIMIT_SECONDS:
            raise SystemExit("The worker requires the five-hour supervisor.")
        deadline = Deadline(expires)
        _platform.on_termination(
            lambda signum, frame: (_ for _ in ()).throw(BlockWindowEnd("Supervisor time limit reached.")),
        )
        rt = load_runtime()
        deadline.check()
        config = rt.read_json(config_path)
        prep, audit, schedules, references, checked = rt.preflight(config, deadline.check)
        return execute(config, prep, audit, schedules, references, checked, deadline)
    with (output / "execution.lock").open("a+") as lock:
        try:
            _platform.lock_exclusive(lock)
        except BlockingIOError:
            subject = "The pilot" if pilot == BOOTSTRAP else "This experiment"
            raise SystemExit(f"{subject} is already running in another terminal.")
        if not args.execute:
            rt = load_runtime()
            rt.preflight(rt.read_json(config_path))
            logger.info(f"PASS: preflight {pilot.scope}. No new models, training or inference.", extra={"flush": True})
            return 0
        started = time.time()
        env = os.environ.copy()
        env[deadline_key] = str(started + HARD_LIMIT_SECONDS - STOP_RESERVE_SECONDS)
        try:
            prefix = "" if pilot.name == "bootstrap" else "orthomosaic."
            result = supervise(
                [sys.executable, "-m", f"uavdamage.experiments.yolo.{prefix}run_{pilot.stem}", "--worker"], env
            )
        except KeyboardInterrupt:
            result = 130
        write_json(
            output / "last_invocation.json",
            {
                "started_at_unix": started,
                "elapsed_seconds": time.time() - started,
                "maximum_wall_seconds": HARD_LIMIT_SECONDS,
                "exit_code": result,
                "next_block_started": False,
            },
        )
        if result != 0 and state_path.exists():
            state = json.loads(state_path.read_text())
            if state["status"] == "IN_PROGRESS":
                state.update(
                    status="PAUSED_BUDGET" if result == 75 else "STOPPED",
                    error="The supervisor stopped the process. Artifacts preserved. Partial runs will not be retried.",
                )
                save_state(state)
            logger.info(f"Review completed and pending work: {output / 'estado_es.md'}", extra={"flush": True})
        elif result != 0:
            (output / "estado_es.md").write_text(
                f"# {pilot.title} sin iniciar\n\nLas comprobaciones previas no terminaron. No se inició ningún "
                f"entrenamiento. Revisa el registro de la terminal.\n"
            )
            logger.info(f"Training did not start. Status: {output / 'estado_es.md'}", extra={"flush": True})
        return result


@dataclass(frozen=True)
class PilotCommand:
    """Bind the existing command module's paths and callbacks to a single pilot.

    Import the training runtime only after command-line and deadline checks.
    Each module retains its own paths even when several pilots share a process.
    """

    driver: ModuleType
    pilot: Pilot
    runtime_module: str
    check_authorization: Callable | None = None
    update_handoff: Callable | None = None

    def load_runtime(self):
        """Import the treatment-specific runtime only when a command needs it."""
        return import_module(self.runtime_module)

    def synchronize_local_state(self, state):
        """Update the local handoff for this pilot without granting new permissions."""
        synchronize_local_state(self.pilot, self.driver.ROOT, self.driver.STATE, state,
                                update_handoff=self.update_handoff)

    def write_progress(self, state):
        """Write the Spanish progress report for the current fold states."""
        write_progress(self.pilot, self.driver.OUTPUT, state)

    def save_state(self, state):
        """Save the execution record before updating the handoff and progress report."""
        write_json(self.driver.STATE, state)
        self.driver.synchronize_local_state(state)
        self.driver.write_progress(state)

    def execute(self, config, prep, audit, schedules, references, checked, deadline):
        """Bind the pilot runtime and report builder to the shared fold loop."""
        runtime = self.load_runtime()
        report = import_module(f"uavdamage.reporting.report_{self.pilot.stem}")
        return execute(
            config, prep, audit, schedules, references, checked, deadline,
            pilot=self.pilot, rt=runtime, aggregate=report.aggregate,
            state_path=self.driver.STATE, config_path=self.driver.CONFIG,
            save_state=self.save_state, check_authorization=self.check_authorization,
        )

    def main(self):
        """Dispatch the driver's command line through the shared supervisor."""
        return main(self.pilot, self.driver.__doc__, self.load_runtime, self.execute, self.save_state)
