# RTMDet: identical five-round recipe in two manual sessions — 2026-10-20

Miguel requested the same experiment in two terminal commands, with results
unchanged by the pause. The pause is at an independent fold boundary, after
fold3 has completed30 epochs, fixed evaluation and artifact verification.
Session1 runs folds1–3; session2 runs folds4–5. Each fold already starts a new
model/AdamW optimizer from the same official checkpoint and seed17. No trained
state crosses fold boundaries. No epoch, learning-rate, optimizer, mask,
augmentation, source population or evaluation rule changes.

## Scope and runtime

The scientific recipe remains the exact hash-verified
`configs/uav_rtmdet_execution_seed17.json`; the new configuration only schedules
its five complete rounds into3+2. All3,242 buildings still receive one held-out
evaluation. The primary reference is YOLO pooled/global macroF1
0.42357982120034654. The final combined report is produced only after all5 rounds.

This owner request supersedes the total-cost refusal for this new two-session
scope. The old <=1.5x launch, failed timing receipt, technical checkpoint and all
historical registrations remain closed/unchanged. No new timing epoch is run.
The previous9.4386h total training/validation estimate remains: approximately
5.49h for session1 and3.95h for session2, plus fixed inference/scoring/checks.
Splitting does not reduce total work; durations can vary. There is no automatic
wall-clock truncation within a session and no automatic start of session2.
Disk admission requires4GiB before session1 and2GiB before session2, accounting
for its two remaining folds; each fold still requires at least1GiB free.
Existing outputs are never deleted to satisfy these checks.

Only owner terminal execution of these5 trainings/150 epochs is authorized.
Assistant scientific execution, extra model/seed, within-fold resume, partial
retry, backend change, downloads, installation, Git and Laura remain excluded.
An interrupted session preserves its files and closes both remaining gates;
it requires review before any retry. A planned stop after full session1 is a
successful pause, and session2 is already within the requested scope.

## Preservation and checks

New ignored output root:
`outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/split_execution_20261020/`.
The original runner/adapter/evaluator/config remain unchanged. The new runner
reuses the original initialization, epoch implementation, deterministic loader,
native losses and saved-mask evaluator. All49 versions, source/config/weight
hashes, full data/group separation and historical registration are checked.

Each complete fold has a manifest of checkpoint,30-epoch history/curves,
predictions, packed masks and other output hashes. Session2 verifies all3
completed folds, masks and provenance before training. Changed source, model,
recipe, data or session1 outputs cause a stop. Repeating a completed command
performs verification without retraining. A partial round is never reused.
The second session does not load the first session's optimizer: its two folds
start fresh, exactly as they would in an uninterrupted five-fold loop.

The equivalence check uses the actual pinned RTMDet native model, official
checkpoint and30 epochs on artificial images. It compares five uninterrupted
rounds with3+2 rounds in fresh processes: every epoch model hash/loss, final
optimizer tensors, RGB-only predictions, saved masks and grouped metrics must
match exactly. Timing, process IDs and checkpoint ZIP container metadata are
not numerical results. This verifies the scheduling change in the current CPU
environment; the expensive real UAV experiment is not run twice. Exact equality
is conditional on preserving the prepared environment and inputs across sessions.

## Commands for Miguel

Open macOS Terminal. Keep power connected, lid open and Terminal running until
the selected session prints its completion message. The launcher uses caffeinate.

First session:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_rtmdet_split.sh parte1
```

Wait for `PARTE 1 TERMINADA: 3 rondas completas`. Terminal can then be closed and
the computer turned off. Do not interrupt an epoch to create the planned pause.

Later, open Terminal and run the second session:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_rtmdet_split.sh parte2
```

Expected final message: `TERMINADO: 5 rondas, 150 épocas, 3.242 edificios`.
The Spanish result is `resultado_es.md` in the new ignored output root. It compares
pooled F1 and severe/minority/source safeguards, with calibration, segmentation
and all inherited breakdowns. Scientific decision remains PENDING until review.
No intermediate result authorizes tuning between commands.

Read-only preflight: `bash scripts/run_uav_rtmdet_split.sh verify`.
Saved-result verification after completion:
`bash scripts/run_uav_rtmdet_split.sh verify-results`.

The split itself changes no scientific method or leakage control. Existing
one-seed/development/annotation-centered-crop/unknown-pretraining and incomplete
flight/perceptual-group limitations remain. Idalia's destroyed class has one
sample. Laura stays isolated. No automatic KEEP or generalization claim.

## Changed files

New: `configs/uav_rtmdet_split_seed17.json`, `scripts/run_uav_rtmdet_split.py`,
`scripts/run_uav_rtmdet_split.sh`, `tests/test_uav_rtmdet_split.py`, and this
protocol. README and the formal UAV registry are updated at readiness; local
execution plan/workflow/state and artificial equivalence receipts stay ignored.
