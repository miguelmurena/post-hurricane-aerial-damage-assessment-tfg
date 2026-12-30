"""Miguel's interactive launcher: no installation/download without typed consent."""
from __future__ import annotations

import argparse
import fcntl
import importlib
import importlib.metadata
import json
import os
import signal
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from uavdamage.experiments.classification import uav_pretrained_model_screen as experiment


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
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Ya hay un experimento o preparación de estos modelos en marcha. Espera a que termine.") from None
        yield


def consent(word, explanation):
    print(explanation, flush=True)
    experiment.require(sys.stdin.isatty(), "Esta autorización debe escribirse en Terminal, sin tuberías ni respuestas automáticas.")
    answer = input(f"Escribe {word} para autorizar esta acción; cualquier otra respuesta cancela: ").strip()
    experiment.require(answer == word, "Acción cancelada sin iniciar instalación/descarga.")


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
        allowed = host == "huggingface.co" or any(host.endswith(suffix) for suffix in (".huggingface.co", ".hf.co", ".xethub.hf.co"))
        experiment.require(parsed.scheme == "https" and allowed, "Download redirect outside allowed HTTPS storage")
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
    record = experiment.read_json(experiment.OUT / "vendor_complete.json")
    experiment.require(record["config_sha256"] == experiment.sha256(experiment.CONFIG), "Vendor setup config changed")
    for name, digest in record["source_hashes"].items():
        experiment.require(experiment.sha256(experiment.OUT / "vendor" / name) == digest, f"Installed model definition changed: {name}")
    experiment.environment_check(c, vendor=True)


def setup(c):
    vendor = vendor_path()
    complete = experiment.OUT / "vendor_complete.json"
    if complete.exists():
        verify_vendor(c)
        print("Preparación de librerías ya verificada; no se reinstala nada.")
        return
    experiment.require(not vendor.exists(), "Instalación parcial encontrada. Detente y comparte el mensaje; no se sobrescribe.")
    deps = [f"{name}=={version}" for name, version in c["environment"]["vendor"].items()]
    consent("INSTALAR", "Se instalarán cuatro librerías desde PyPI para cargar estos modelos:\n"
            + "\n".join(deps)
            + f"\nDestino separado: {vendor}\nNo cambia los paquetes de .venv ni descarga pesos o imágenes. "
              "Se enviarán a PyPI las solicitudes de esos paquetes. Después habrá pruebas técnicas con imágenes sintéticas.")
    import certifi
    env = dict(os.environ)
    env["PIP_CERT"] = certifi.where()
    env["PIP_CACHE_DIR"] = str(experiment.OUT / "pip_cache")
    vendor.mkdir()
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps",
                    "--only-binary=:all:", "--target", str(vendor), *deps], check=True, env=env)
    importlib.invalidate_caches()
    experiment.environment_check(c, vendor=True)
    source_hashes = {}
    for name in ("timm/models/eva.py", "timm/models/convnext.py", "timm/models/_factory.py", "timm/layers/pos_embed_sincos.py"):
        source_hashes[name] = experiment.sha256(vendor / name)
    # Three architecture checks on zeros only; these are not scientific runs.
    for model_id in experiment.MODELS:
        encoder = experiment.build_encoder(c, model_id, synthetic=True)
        print(f"Arquitectura {model_id}: entrada 160×160, salida {encoder.num_features}, congelada: OK")
        del encoder
    experiment.write_json(complete, {"config_sha256": experiment.sha256(experiment.CONFIG),
                                    "packages": c["environment"]["vendor"], "source_hashes": source_hashes,
                                    "synthetic_architectures_checked": list(experiment.MODELS), "scientific_runs": 0})
    print("Librerías listas. Ahora puedes ejecutar un modelo cada vez.")


def acquire_weight(c, model_id):
    spec = c["models"][model_id]
    path = experiment.OUT / "weights" / f"{model_id}.safetensors"
    if path.exists():
        experiment.require(path.stat().st_size == spec["size_bytes"] and experiment.sha256(path) == spec["sha256"],
                           "El peso local no coincide. Detente sin borrarlo.")
        print("Pesos locales ya verificados; no se descargan de nuevo.")
        return path
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{spec['filename']}"
    consent("DESCARGAR", f"Se descargará únicamente {spec['display_name']} ({spec['size_bytes'] / 1e6:.1f} MB) "
            f"desde Hugging Face y su almacenamiento HTTPS. No se suben imágenes.\n"
            f"Versión: {spec['revision']}\nLicencia: {spec['license']}\nRevisa sus condiciones: {spec['license_url']}\n"
            "Al escribir DESCARGAR confirmas que autorizas este acceso y has revisado las condiciones de uso de los pesos.\n"
            f"Destino local ignorado: {path}")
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
                print(f"Descarga: {size / 1e6:.1f}/{spec['size_bytes'] / 1e6:.1f} MB", flush=True)
                last = size
    experiment.require(size == spec["size_bytes"] and experiment.sha256(tmp) == spec["sha256"], "Weight size/hash mismatch")
    tmp.replace(path)
    experiment.write_json(path.with_suffix(".provenance.json"), {"repo": spec["repo"], "revision": spec["revision"],
                         "sha256": spec["sha256"], "size_bytes": size, "manual_consent": "DESCARGAR"})
    print("Descarga y huella SHA-256 verificadas.")
    return path


def progress(model_id, status, **details):
    value = {"model_id": model_id, "status": status, "updated_on": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **details}
    experiment.write_json(experiment.OUT / "status.json", value)
    # Additive update only: preserve the shadow candidate and all historical gates.
    state = experiment.read_json(experiment.STATE)
    block = state["pretrained_model_screen_seed17"]
    block.setdefault("model_progress", {})[model_id] = value
    if status == "STARTED":
        block.setdefault("consumed_manual_models", []).append(model_id)
    block["completed_models"] = [k for k in experiment.MODELS
                                  if block.get("model_progress", {}).get(k, {}).get("status") == "COMPLETED"]
    if status == "STOPPED_PARTIAL":
        block["status"] = "PARTIAL_REQUIRES_REVIEW"
    elif len(block["completed_models"]) == 3:
        block["status"] = "COMPLETED_REVIEW_PENDING"
        state["status"] = "PRETRAINED_MODEL_SCREEN_COMPLETED_REVIEW_PENDING"
        state["current_candidate"]["status"] = "COMPLETED_REVIEW_PENDING"
        state["current_review_gate"]["training_authorized"] = False
        state["current_review_gate"]["new_inference_authorized"] = False
        state["current_review_gate"]["required_action"] = "Review the fixed comparison; further seeds or fine-tuning need separate authorization."
    experiment.write_json(experiment.STATE, state)


def main(argv=None):
    p = argparse.ArgumentParser(description="Tres modelos, un experimento manual por modelo, Laura aislado.")
    p.add_argument("action", choices=["prepare", "setup", "dinov3", "convnextv2", "lingbot", "compare"])
    args = p.parse_args(argv)
    if experiment.REGISTRATION.exists():
        record = experiment.read_json(experiment.REGISTRATION)
        experiment.require(not record["status"].startswith("SUPERSEDED"),
                           "Este lanzador solo clasificaba recortes y ha sido sustituido. Usa bash scripts/run_uav_pretrained_segmentation.sh setup.")
    c = experiment.load_config()
    experiment.metrics.branch_check()
    experiment.environment_check(c)
    if args.action == "prepare":
        # Offline preparation only; caller registers sources after tests/docs are final.
        folds, audit = experiment.audit_data(c, assets=True)
        experiment.make_visual_audit(c, folds, audit)
        experiment.write_json(experiment.OUT / "preparation_audit.json", audit)
        print(f"Preparación offline: {audit['unique_samples']} edificios, 5 fuentes, cero lecturas del evento final.")
        return
    experiment.registration_check(c)
    with exclusive_lock():
        if args.action == "compare":
            report = experiment.comparison_report(c)
            print(f"Informe: {report}")
            return
        vendor_path()
        if args.action == "setup":
            setup(c)
            return
        model_id = args.action
        verify_vendor(c)
        folder = experiment.OUT / "models" / model_id
        if (folder / "complete.json").exists():
            experiment.verify_candidate(c, model_id)
            print("Experimento completo ya verificado. No se repite entrenamiento ni extracción.")
        else:
            experiment.require(not folder.exists(), "Experimento parcial: no repetir, reanudar ni borrar sin autorización separada.")
            block = experiment.read_json(experiment.STATE)["pretrained_model_screen_seed17"]
            experiment.require(block["status"] != "PARTIAL_REQUIRES_REVIEW",
                               "Otro modelo de este bloque quedó parcial. Revisa ese error antes de avanzar.")
            # Check data BEFORE a download or any scientific model access.
            experiment.audit_data(c, assets=True)
            weight = acquire_weight(c, model_id)
            log_dir = experiment.OUT / "logs"
            log_dir.mkdir(exist_ok=True)
            with (log_dir / f"{model_id}_{time.strftime('%Y%m%d_%H%M%S')}.log").open("a") as log:
                previous = sys.stdout
                sys.stdout = Tee(previous, log)
                try:
                    experiment.run_candidate(c, model_id, weight,
                                             lambda status, **details: progress(model_id, status, **details))
                finally:
                    sys.stdout = previous
        report = experiment.comparison_report(c)
        print(f"TERMINADO: {model_id}, 5/5 clasificadores, época 30.\nInforme: {report}\n"
              "El siguiente modelo requiere que ejecutes su comando; no arranca automáticamente.")


def terminate(signum, frame):
    raise KeyboardInterrupt(f"Signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"\nDETENIDO: {exc}\nConserva los archivos y comparte el mensaje si el experimento había empezado.", file=sys.stderr)
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
