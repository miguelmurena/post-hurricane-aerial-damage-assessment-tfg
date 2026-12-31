"""Manual, bounded RTMDet execution. No downloader or installer in this driver."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import math
import random
import signal
import shutil
import time

import numpy as np
import psutil
import torch

from uavdamage._logging import get_logger
from uavdamage import _platform
from uavdamage.experiments.rtmdet import uav_rtmdet_experiment as exp
from uavdamage.experiments.rtmdet.uav_rtmdet_adapter import build_model, transfer_weights, batch_loss

logger = get_logger(__name__)


def gate(action, *, consume=False):
    state = exp.read_json(exp.STATE)
    block = state["rtmdet_five_orthomosaics_seed17"]["execution_preparation_20261018"]
    exp.require(state["current_candidate"]["candidate_id"] == "UAV-RTMDET-FIVE-ORTHO-R160-S17",
                "Another candidate is current")
    exp.require(block["manual_terminal_only"] and not block["assistant_scientific_execution_authorized"]
                and not block["final_event_access_authorized"], "Manual-only scope changed")
    exp.require(block.get(action + "_authorized") is True and not block.get(action + "_consumed", False),
                f"Action {action} requires a fresh bounded owner scope")
    if consume:
        block[action + "_consumed"] = True
        block[action + "_authorized"] = False
        exp.write_json(exp.STATE, state)
    return block


def progress(status, **details):
    state = exp.read_json(exp.STATE)
    block = state["rtmdet_five_orthomosaics_seed17"]
    block["status"] = status
    block["execution_preparation_20261018"]["status"] = status
    block["execution_preparation_20261018"]["progress"] = details
    state["current_candidate"]["status"] = status
    state["current_review_gate"]["status"] = status
    if status in {"COMPLETED_REVIEW_PENDING", "PARTIAL_REQUIRES_REVIEW", "TIME_BUDGET_FAILED"}:
        for name in ("timing", "science"):
            block["execution_preparation_20261018"][name + "_authorized"] = False
        state["current_review_gate"].update(training_authorized=False, new_inference_authorized=False,
                                            manual_launch_available=False)
    exp.write_json(exp.STATE, state)
    exp.write_json(exp.OUT / "status.json", {"status": status, **details})


@contextmanager
def lock():
    path = exp.ROOT / "outputs/local_context/uav_native_instance_screen_seed17/execution.lock"
    with path.open("a") as handle:
        try:
            _platform.lock_exclusive(handle)
        except BlockingIOError as error:
            raise RuntimeError("Another experiment is running") from error
        try:
            yield
        finally:
            _platform.unlock(handle)


def initialize(c):
    config = c
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    torch.set_num_threads(config["training"]["threads"])
    torch.use_deterministic_algorithms(True)
    model = build_model()
    receipt = transfer_weights(model, exp.weight(config))
    decayed, plain = [], []
    for name, parameter in model.named_parameters():
        (plain if parameter.ndim == 1 or name.endswith(".bias") else decayed).append(parameter)
    optimizer = torch.optim.AdamW([dict(params=decayed, weight_decay=.05), dict(params=plain, weight_decay=0.)],
                                 lr=config["training"]["lr"], betas=(.9, .999), eps=1e-8)
    return model, optimizer, receipt


def learning_rate(step, steps_per_epoch, c):
    config = c
    warmup = config["training"]["warmup_epochs"] * steps_per_epoch
    total = 30 * steps_per_epoch
    if step < warmup:
        factor = .001 + .999 * (step + 1) / warmup
    else:
        phase = (step - warmup) / max(total - warmup - 1, 1)
        factor = .05 + .95 * (1 + math.cos(math.pi * phase)) / 2
    return config["training"]["lr"] * factor


def run_epoch(model, optimizer, batches, epoch, steps_per_epoch, c, *, train):
    config = c
    model.train(train)
    total, count, steps = {}, 0, 0
    started = time.perf_counter()
    peak = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for index, items in enumerate(batches):
            if train:
                lr = learning_rate((epoch - 1) * steps_per_epoch + index, steps_per_epoch, config)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
            loss, parts = batch_loss(model, items)
            if train:
                loss.backward()
                exp.require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                            "Nonfinite native gradient")
                optimizer.step()
                steps += 1
            for name, value in parts.items():
                total[name] = total.get(name, 0.) + float(value.detach()) * len(items)
            count += len(items)
            peak = max(peak, psutil.Process().memory_info().rss)
    return {"loss": {k: v / count for k, v in total.items()}, "samples": count,
            "optimizer_steps": steps, "seconds": time.perf_counter() - started, "peak_rss_bytes": peak}


def model_hash(model):
    value = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        value.update(name.encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def technical_check(c):
    """Trusted pretrained loading and native steps on artificial images only."""
    config = c
    exp.common.shared.metrics.branch_check()
    exp.environment_check()
    block=exp.read_json(exp.STATE)['rtmdet_five_orthomosaics_seed17']['execution_preparation_20261018']
    exp.require(block.get('pretrained_artificial_check_authorized') is True,
                'Pretrained artificial check is not authorized')
    model, optimizer, transfer = initialize(config)
    from uavdamage.experiments.rtmdet.uav_rtmdet_adapter import training_item, predict_rgb
    rng = np.random.default_rng(17)
    image = rng.integers(0,256,(160,160,3),dtype=np.uint8)
    building = np.zeros((160,160),dtype=bool)
    building[32:128,32:128] = True
    valid = np.ones_like(building)
    valid[:16] = False
    image[~valid] = 0
    before = model_hash(model)
    model.train()
    loss, parts = batch_loss(model, [training_item(image,building,valid,2,[32,32,128,128]) for _ in range(2)])
    loss.backward()
    exp.require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                'Pretrained artificial gradients nonfinite')
    optimizer.step()
    exp.require(before != model_hash(model), 'Artificial optimizer did not change model')
    model.eval()
    prediction = predict_rgb(model,image)
    receipt = dict(status='PASS_ARTIFICIAL_ONLY',weight_sha256=config['weight']['sha256'],
                   config_sha256=exp.sha256(exp.CONFIG),source_pins=exp.source_pins(),
                   transfer=transfer,loss={k:float(v.detach()) for k,v in parts.items()},
                   artificial_images=2,optimizer_steps=1,rgb_prediction_instances=len(prediction),
                   uav_asset_reads=0,final_event_reads=0,scientific_trainings=0,
                   technical_parameters_reused_for_science=False)
    exp.write_json(exp.OUT / 'pretrained_artificial_check.json',receipt)
    return receipt


def check_ready(c):
    config = c
    exp.weight(config)
    r = exp.read_json(exp.OUT / 'pretrained_artificial_check.json')
    exp.require(r['status']=='PASS_ARTIFICIAL_ONLY' and r['weight_sha256']==config['weight']['sha256']
                and r['config_sha256']==exp.sha256(exp.CONFIG) and r['source_pins']==exp.source_pins(),
                'Pretrained artificial compatibility check missing/stale')
    free = shutil.disk_usage(exp.ROOT).free
    exp.require(free >= 4 * 1024**3, 'Five rounds require at least 4 GiB of free space')
    return free


def timing(c, folds, targets):
    config = c
    path = exp.OUT / "timing"
    exp.require(not path.exists(), "Timing already attempted; preserve it for review")
    gate("timing", consume=True)
    path.mkdir()
    model, optimizer, transfer = initialize(config)
    fold = folds[0]
    train = exp.loader(fold["train"], fold["manifest"], targets, epoch=1)
    val = exp.loader(fold["val"], fold["manifest"], targets)
    a = run_epoch(model, optimizer, train, 1, len(train), config, train=True)
    b = run_epoch(model, optimizer, val, 1, len(train), config, train=False)
    start = time.perf_counter()
    torch.save(dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), epoch=1,
                    scientific_initialization_forbidden=True), path / "technical_only.pt")
    saving = time.perf_counter() - start
    projection = 0.
    for f in folds:
        n = math.ceil(len(f["train"]) / 16)
        v = math.ceil(len(f["val"]) / 16)
        projection += 30 * (a["seconds"] * n / len(train) + b["seconds"] * v / len(val)) + saving
    ceiling = config["cost"]["historical_training_seconds"] * config['cost']['maximum_ratio']
    result = dict(status="PASS" if projection <= ceiling else "TIME_BUDGET_FAILED",
                  train=a, validation_loss_only=b, checkpoint_seconds=saving,
                  projected_five_fold_training_seconds=projection, budget_seconds=ceiling,
                  quality_metrics_read=False, native_transfer=transfer,
                  excludes_final_inference=True, estimate_not_guarantee=True,
                  config_sha256=exp.sha256(exp.CONFIG), source_pins=exp.source_pins())
    exp.write_json(path / "receipt.json", result)
    del model, optimizer
    logger.info(
        f"Projected training time: {projection / 3600:.2f} h. Budget: {ceiling / 3600:.2f} h.", extra={"flush": True}
    )
    if result["status"] != "PASS":
        progress("TIME_BUDGET_FAILED", timing_receipt=str(path / "receipt.json"))
        raise RuntimeError("Projected cost exceeds 1.5 times the YOLO cost. The scientific experiment will not start.")
    return result


def scientific(c, folds, targets, audit):
    config = c
    run = exp.OUT / "scientific"
    exp.require(not run.exists(), "Scientific run already attempted; do not retry or resume")
    gate("science", consume=True)
    run.mkdir()
    progress("RUNNING_MANUAL", planned_trainings=5, planned_epochs=150)
    records, timings = [], []
    for index, fold in enumerate(folds):
        exp.require(
            shutil.disk_usage(exp.ROOT).free >= 1024**3,
            'Insufficient space. Partial results preserved for review',
        )
        folder = run / fold["info"]["fold_id"]
        folder.mkdir()
        model, optimizer, transfer = initialize(config)
        history = []
        steps = math.ceil(len(fold["train"]) / 16)
        for epoch in range(1, 31):
            train = run_epoch(
                model,
                optimizer,
                exp.loader(fold["train"], fold["manifest"], targets, epoch=epoch),
                epoch,
                steps,
                config,
                train=True,
            )
            val = run_epoch(
                model,
                optimizer,
                exp.loader(fold["val"], fold["manifest"], targets),
                epoch,
                steps,
                config,
                train=False,
            )
            history.append(dict(epoch=epoch, train=train, validation=val, model_sha256=model_hash(model)))
            exp.write_json(folder / "epoch_history.json", history)
            progress("RUNNING_MANUAL", fold=index + 1, epoch=epoch, completed_folds=index)
            logger.info(
                f"Round {index + 1}/5 — epoch {epoch}/30 — TRAIN loss {sum(train['loss'].values()):.4f}. "
                f"VALIDATION {sum(val['loss'].values()):.4f}",
                extra={"flush": True},
            )
        torch.save(
            dict(
                state_dict=model.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=30,
                seed=17,
                fold=fold["info"]["fold_id"],
                config_sha256=exp.sha256(exp.CONFIG),
            ),
            folder / "epoch30.pt",
        )
        exp.write_json(
            folder / 'checkpoint_hash.json',
            {
                'sha256': exp.sha256(folder / 'epoch30.pt'),
                'model_sha256': model_hash(model),
                'epochs_completed': 30,
                'seed': 17,
            },
        )
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axis = plt.subplots(figsize=(8, 4))
        for field in ("train", "validation"):
            axis.plot(range(1, 31), [sum(h[field]["loss"].values()) for h in history], label=field)
        axis.set(xlabel="Epoch", ylabel="Native loss", title=fold["info"]["fold_id"])
        axis.legend()
        fig.tight_layout()
        fig.savefig(folder / "loss_curves.png", dpi=140)
        plt.close(fig)
        evaluation_start = time.perf_counter()
        predictions = exp.evaluate(
            config, model, fold["val"], fold, targets, folder, audit["representative_sample_ids"]
        )
        records.extend(predictions)
        timings.append(
            dict(
                fold=fold["info"]["fold_id"],
                training_seconds=sum(h['train']['seconds'] for h in history),
                validation_seconds=sum(h['validation']['seconds'] for h in history),
                inference_scoring_saving_seconds=time.perf_counter() - evaluation_start,
                native_transfer=transfer,
            )
        )
        del model, optimizer
    exp.write_json(exp.OUT / "predictions.json", records)
    result = exp.report(config, records, timings)
    verify_saved(config, folds, targets)
    artifacts = [
        exp.OUT / name
        for name in ('comparison.json', 'predictions.json', 'resultado_es.md', 'timing/receipt.json')
    ]
    for fold in folds:
        folder = run / fold['info']['fold_id']
        artifacts += [
            folder / name
            for name in ('checkpoint_hash.json', 'epoch_history.json', 'predictions.json', 'mask_hashes.json')
        ]
    exp.write_json(
        exp.OUT / "complete.json",
        dict(
            config_sha256=exp.sha256(exp.CONFIG),
            source_pins=exp.source_pins(),
            artifact_hashes={p.relative_to(exp.OUT).as_posix(): exp.sha256(p) for p in artifacts},
        ),
    )
    progress(
        "COMPLETED_REVIEW_PENDING",
        macro_f1=result["rtmdet"]["pooled"]["macro_f1"],
        report=str(exp.OUT / "resultado_es.md"),
    )


def verify_saved(c, folds, targets):
    config = c
    if (exp.OUT/'complete.json').exists():
        complete=exp.read_json(exp.OUT/'complete.json')
        exp.require(complete['config_sha256']==exp.sha256(exp.CONFIG) and complete['source_pins']==exp.source_pins(),
                    'Completed experiment source/config changed')
        for name,digest in complete['artifact_hashes'].items():
            exp.require(exp.sha256(exp.OUT/name)==digest, f'Completed artifact changed: {name}')
    rebuilt = []
    for fold in folds:
        folder = exp.OUT / "scientific" / fold["info"]["fold_id"]
        history = exp.read_json(folder / 'epoch_history.json')
        checkpoint = exp.read_json(folder / 'checkpoint_hash.json')
        exp.require([h['epoch'] for h in history]==list(range(1,31))
                    and all(h['train']['samples']==len(fold['train']) and h['validation']['samples']==len(fold['val'])
                            and h['train']['optimizer_steps']==math.ceil(len(fold['train'])/16)
                            and h['validation']['optimizer_steps']==0 for h in history),
                    'Scientific epoch coverage changed')
        exp.require(checkpoint['sha256']==exp.sha256(folder/'epoch30.pt')
                    and checkpoint['model_sha256']==history[-1]['model_sha256'], 'Final checkpoint changed')
        pins = exp.read_json(folder / "mask_hashes.json")
        exp.require(set(pins)=={f"masks/{r['sample_id']}.npz" for r in fold['val']}, 'Saved mask population changed')
        for row in fold["val"]:
            p = folder / "masks" / f"{row['sample_id']}.npz"
            exp.require(exp.sha256(p) == pins[p.relative_to(folder).as_posix()], "Saved mask changed")
            with np.load(p, allow_pickle=False) as saved:
                masks = np.unpackbits(saved["masks"], axis=-1)[..., :160].astype(bool)
                exp.require(masks.shape==(int(saved['count']),160,160)
                            and len(saved['labels'])==len(saved['scores'])==int(saved['count']),
                            'Invalid persisted prediction geometry/count')
                instances = [dict(mask=m, confidence=float(s), class_id=int(k))
                             for m, s, k in zip(masks, saved["scores"], saved["labels"])]
            _, target, valid = exp.common.load_supervision(row, fold["manifest"], targets[row["sample_id"]])
            rebuilt.append(exp.common.evaluate_instances(row, instances, target, valid))
    exp.require(rebuilt == exp.read_json(exp.OUT / "predictions.json"), "Saved masks do not reconstruct predictions")
    exp.require(exp.common.grouped_metrics(rebuilt, config) == exp.read_json(exp.OUT / "comparison.json")["rtmdet"],
                "Recomputed saved-mask metrics differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "verify", "technical-check", "all", "verify-results"))
    args = parser.parse_args()
    experiment_config = exp.load_config()
    if args.action == 'technical-check':
        with exp.offline(), lock():
            technical_check(experiment_config)
        logger.info(
            'Official weights compatible. Synthetic step and RGB prediction verified. No scientific training.'
        )
        return
    if args.action == "prepare":
        with exp.offline():
            exp.prepare(experiment_config)
        logger.info("Setup verified for five rounds. No model was run.")
        return
    with exp.offline(), lock():
        logger.info('Checking files, split isolation and the overall YOLO baseline…', extra={"flush": True})
        folds, targets, audit, _ = exp.verify(experiment_config)
        if args.action == "verify":
            check_ready(experiment_config)
            logger.info("Setup verified: 3,242 buildings, five rounds, overall baseline 0.42358.")
            return
        if args.action == "verify-results":
            verify_saved(experiment_config, folds, targets)
            logger.info("Results rebuilt from saved masks without running models.")
            return
        if (exp.OUT / "complete.json").exists():
            verify_saved(experiment_config, folds, targets)
            logger.info(f"Result already complete: {exp.OUT / 'resultado_es.md'}")
            return
        try:
            check_ready(experiment_config)
            logger.info(
                'Ready. Time one technical epoch first. If within budget, run 5 rounds of 30 epochs.',
                extra={"flush": True},
            )
            receipt_path = exp.OUT / "timing/receipt.json"
            if receipt_path.exists():
                receipt = exp.read_json(receipt_path)
                exp.require(
                    receipt["status"] == "PASS"
                    and receipt["config_sha256"] == exp.sha256(exp.CONFIG)
                    and receipt["source_pins"] == exp.source_pins(),
                    "Timing missing/stale/failed",
                )
            else:
                timing(experiment_config, folds, targets)
            scientific(experiment_config, folds, targets, audit)
        except BaseException:
            # Preserve every partial artifact; no automatic resume/retry.
            if (
                not (exp.OUT / "status.json").exists()
                or exp.read_json(exp.OUT / "status.json")["status"] != "TIME_BUDGET_FAILED"
            ):
                progress("PARTIAL_REQUIRES_REVIEW")
            raise
    logger.info(f"COMPLETE: RTMDet, five orthomosaics, 3,242 buildings.\n{exp.OUT / 'resultado_es.md'}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
