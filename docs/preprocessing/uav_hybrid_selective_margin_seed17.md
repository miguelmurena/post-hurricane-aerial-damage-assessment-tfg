# Selective YOLO correction of MobileNet — fixed margin 0.20, seed 17

Prepared 2026-10-13, `UAV-HYBRID-SELECTIVE-MARGIN020-R160-S17`.
**Reviewed outcome** — [REJECT at seed 17](uav_hybrid_selective_margin_seed17_results.md).
The fixed margin failed the joint objective. The following text records the original protocol.

Scientific decision before execution: **PENDING**. Miguel authorized the
proposed fixed cached test with “vale, prueba eso”. This is one evaluation,
with no new model training or inference and no threshold search.

## Hypothesis and exact frozen rule

The previous severe union raises severe recall to 0.73976 but reduces
MobileNet macro F1 from 0.51657 to 0.47877 through additional false alerts.
Restricting corrections to uncertain minor/severe disagreements may preserve
useful recoveries while avoiding confident incorrect corrections. Existing
MobileNet overfitting and overconfidence may make this restriction ineffective.

Use MobileNet by default. For the **same saved proposal**, change its class
only when all three conditions hold:

1. MobileNet predicts **class 1, minor damage**.
2. YOLO predicts class 2 (major damage) or class 3 (destroyed).
3. `p_mobile[1] - p_mobile[yolo_class] <= 0.20`.

Keep YOLO's severe subclass for the override; keep MobileNet otherwise.
Class 0 is ineligible, and agreements or disagreements between two severe
classes keep MobileNet. Compare the single YOLO subclass probability, not
the sum of major and destroyed probabilities. The margin is inclusive and
computed from decimal representations of the saved scores. **0.20 is fixed
before calculating results; no other margin is evaluated.**

Pair by `proposal_index`. True classes, target masks, IoU, source, event and
building identity do not determine class choice. They audit pairing and
score the resulting predictions. Scores must be finite normalized four-class
probabilities and agree with MobileNet's saved class. Keep their upstream
identity: a discrete correction has no fused probability distribution.

## Controlled comparison and success criteria

All **3,242 buildings across five complete orthomosaics**, each evaluated
once in the original four-source TRAIN/one-source evaluation protocol.
Reuse seed 17, epoch 30 predictions, identical YOLO masks, localization
confidence, confidence threshold 0.50 and mask match IoU 0.50. Include
unmatched detections and missed buildings in the pooled four-class metrics.
This is not the mean of the five source macro F1 values.

Reproduce the YOLO and MobileNet baselines exactly before scoring the new
rule. The requested goal requires **both** macro F1 strictly above
0.5165723599624144 and severe recall strictly above 0.6406869220607662.
Recall refers to jointly recognizing major/destroyed damage with the same
mask matching, not any-proposal binary alerts. Report both objectives
separately, false alerts, severe misses, existing source/minority safeguards,
weighted F1, balanced accuracy, per-class precision/recall/F1 and confusion,
source/event/modality breakdowns, coverage, IoU, Dice and mask AP.
Classification probability calibration is unavailable for a discrete rule;
localization confidence calibration remains diagnostic.

Use exactly the same 20 registered representative buildings, four per
orthomosaic, for paired RGB, ground-truth, YOLO, MobileNet and candidate
panels. Do not select representatives based on candidate results.

## Execution boundary and limitations

Independent ignored root:
`outputs/local_context/uav_hybrid_selective_margin_seed17/`.
Freeze source/input/config hashes before scoring. Verify saved training
receipts, full coverage and existing split/building/group/hash isolation.
Block network, model construction and forwards. Stop if any paired inputs
change. Preserve the previous union and all historical model artifacts,
state namespaces and cancellation markers. Never resume partial work or
evaluate another rule automatically.

This is an exploratory hypothesis informed by previous development results.
One seed, known source holdouts, annotation-centered crops, in-sample TRAIN
proposals, possible pretraining overlap and unresolved flight/perceptual
links limit claims. The experiment cannot resolve classifier overfitting or
establish unseen-event performance. Hurricane Laura stays sealed. No
download, dependency, external service, Git operation or deployment.

Even if both objectives pass, no automatic KEEP: independent confirmation
and an agreed false-alert budget remain necessary. If the goal fails, record
the failure without testing more margins under this authorization.

Local commands in the existing environment:

```bash
.venv/bin/python -m scripts.uav_hybrid_selective_margin evaluate
.venv/bin/python -m scripts.uav_hybrid_selective_margin verify
```

Versionable additions: fixed config, evaluator, behavioral tests, this frozen
protocol and a separate results record. README/registry and ignored local
continuity records are updated. Predictions/images/QA remain ignored.
