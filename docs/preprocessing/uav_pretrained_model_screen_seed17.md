# Three pretrained encoders: frozen-feature R160 screen, seed 17

**SUPERSEDED — 2026-10-01:** Miguel clarified that the experiments must find
and segment a building and classify its damage, with directly comparable
YOLO metrics. This classification-only launcher is retired. Use
`uav_pretrained_segmentation_seed17.md` and
`bash scripts/run_uav_pretrained_segmentation.sh setup` instead.
The recipe below is historical and did not produce any scientific runs.

Prepared 2026-10-01. Scientific decision: **PENDING** for every candidate.
No new scientific training or encoder inference has been executed during preparation.

Miguel requested the three strongest practical candidates and Terminal code
for one experiment per model. This request authorizes preparation and the
specified manual launches. It does not authorize assistant execution,
unprompted downloads/installation, another seed, augmentation, full fine-tuning,
localization, or final-event access.

## Candidates and evidence

| Candidate | Exact weights | Why include it | Important limitation |
|---|---|---|---|
| DINOv3 ViT-S/16 | `vit_small_patch16_dinov3.lvd1689m` | Recent self-supervised spatial features; strongest initial research priority | Custom DINOv3 license; general web pretraining, not disaster-specific |
| ConvNeXt V2 Tiny | `convnextv2_tiny.fcmae_ft_in22k_in1k` | Strong modern convolutional comparator, pretrained with FCMAE and subsequently supervised fine-tuning | A mature 2023 architecture, not a new 2026 release; weights CC BY-NC 4.0 |
| LingBot-Vision Small | `vit_small_patch16_lingbot.robbyant` | Frontier 2026 boundary-oriented representation; plausible benefit for structural damage | Less established; nominal 512 input; timm-adopted third-party conversion |

These are the best **candidates to investigate for this local screen**, not
three models already proven to beat this project's YOLO or MobileNet results.
Papers do not establish performance on these UAV folds. Dataset-specific
hypotheses are recorded individually in the config.

Primary sources consulted:

- [DINOv3 paper](https://arxiv.org/abs/2508.10104) and [author repository](https://github.com/facebookresearch/dinov3).
- [ConvNeXt V2 paper](https://arxiv.org/abs/2301.00808) and [author repository](https://github.com/facebookresearch/ConvNeXt-V2).
- [LingBot-Vision paper](https://arxiv.org/abs/2607.05247) and [author repository](https://github.com/Robbyant/lingbot-vision).
- [Pinned timm EVA model definitions](https://github.com/huggingface/pytorch-image-models/blob/v1.0.30/timm/models/eva.py).
- Pinned weight/config repositories:
  [DINOv3](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/3bf4720a82ec2066db88137180ff1f83a675cef0),
  [ConvNeXt V2](https://huggingface.co/timm/convnextv2_tiny.fcmae_ft_in22k_in1k/tree/b1dd46230e80bf4cc3fa0c3c905db2c3ec53a817),
  [LingBot conversion](https://huggingface.co/belfner/vit_small_patch16_lingbot.robbyant/tree/199fa70e7f00a4de4cf4f807d4f1b8ada399781e).

The LingBot conversion is explicitly referenced by timm 1.0.30. Its publisher
reports exact fp32 parity at 512x512 and 384x512 against the author model;
this preparation has **not independently reproduced that parity**, especially
at R160. A model card's older “pending PR” statement does not override the
entrypoints present in the pinned released timm source.

## Prospective experiment

The question is: **which pretrained representation works best with the same
small classifier, on the same frozen UAV crops and source-held-out folds?**
This initial screen freezes every encoder and trains one linear four-class
head. This limits the number of fitted parameters and computational cost in
response to the existing overfitting evidence. It does not measure the maximum
performance attainable with model-specific full fine-tuning.

- Same 3,242 existing R160 building crops: class counts 1,520 / 965 / 460 / 297;
  757 severe buildings (classes 2 and 3).
- Same five whole-orthomosaic folds: validation counts 988 / 577 / 761 / 342 / 574.
  Each building is validation exactly once. Three Ian sources, one Ida, one Idalia.
- Frozen RGB pixels, R160 canvas, no resizing, center crop, contrast, denoising,
  oracle polygon masking, flips, or shadows. No new preprocessing decision.
- Required ImageNet mean/std is an invertible input scale conversion. Invalid
  pixels remain black before normalization. Alpha polygon rejection stays >50%.
- Encoder evaluation mode, no gradients or stochastic augmentation. One
  deterministic extraction of all development crops per model, ordered by ID.
  Features can be reused between folds because this extraction fits no
  parameters or population statistics. Every crop affects only its own features.
- Native timm global average pooling; ViT prefix CLS/register tokens excluded.
  Pretrained encoder normalization remains part of the representation.
- Feature mean/population std is fitted **separately on each fold's TRAIN
  features only**. Constant dimensions use scale 1. Validation never fits it.
  This gives the identical head optimizer a usable feature scale across encoders.
- Seed 17, one `Linear(D,4)` head, no dropout; unweighted cross entropy;
  AdamW lr 0.001, weight decay 0.0001, betas(0.9,0.999), eps 1e-8;
  batch 64, cosine 30 to lr 0.00001. Encoder extraction batch 16.
- CPU/fp32, four threads, deterministic algorithms. No AMP or accelerator changes.
- Exactly 30 epochs per head, final epoch 30 for scoring. Per-epoch train and
  validation loss is diagnostic only. No early stopping or tuning using the
  held-out source. No “best.pt” selection.

Total: **three encoder extractions, 15 head fits, 450 head-training epochs**.
These head epochs have a different cost from YOLO/full-network epochs.
No reliable wall-time estimate is available until these encoders are run here.
The first pass processes the full frozen development population because the
encoder is fixed and only a small head is fitted; no 10/20/30% search is added.

Holding out a source also contains its flight/frame sequence in that split,
and the existing building/perceptual/equivalent-group identifiers are checked
for zero overlap. This reuses the frozen redundancy audit; it is not a fresh
exhaustive perceptual-duplicate investigation. Ian folds do not hold out Ian as
an event. Laura imagery/labels/manifests are never read. General-purpose
pretraining-corpus overlap with public disaster imagery cannot be certified.

R160 is below the nominal inputs of these weights (DINOv3 config 256,
ConvNeXt 224, LingBot 512). The released ViT definitions use dynamic image size;
the launcher sets 160 and validates output shape before reading images through
an encoder. Keeping R160 makes this a controlled existing-input screen, but
can understate potential performance, particularly LingBot. Higher resolution,
CLS pooling, hyperparameter searches and fine-tuning require later experiments.

## Evaluation and decision

OOF metrics use the existing validated evaluator: four-class argmax, first
index on a tie; severe means argmax in classes 2/3, not a tuned probability
threshold. Required outputs: macro/weighted F1, balanced accuracy, each class's
precision/recall/F1, confusion matrix, severe recall/precision/FN/FP, ECE 15,
multiclass sum Brier and NLL. Results are separated by source, event and
imagery modality (`UAS`, displayed as UAV). Macro F1 always averages all four
labels with zero division 0; balanced accuracy averages supported classes.

The report provides a descriptive macro-F1 ranking and a separate severe-recall
leader. To nominate a model for **review before multiseed confirmation**, it
selects the highest severe recall among models with:

1. Equal-source macro F1 no more than 0.01 below the macro-F1 leader.
2. Major/destroyed recall no more than 0.05 below that leader in every
   source/class cell with at least 20 buildings.

Ties use pooled macro F1 then lexical model ID. All FP tradeoffs remain visible;
no unregistered FP constraint or threshold is invented. One seed never permits
automatic adoption or a `KEEP` decision. All formal decisions remain `PENDING`.
No uncertainty interval is claimed from treating correlated crops as independent.

This classifies known building crops. It does not test building localization,
segmentation coverage or missed detections. Historical YOLO and fully fine-tuned
MobileNet scores are contextual, not directly ranked against this frozen-head
protocol. A stronger claim against MobileNet needs a later matched training
protocol, and an end-to-end claim against YOLO needs the same localization stage.

## Terminal runbook

1. Open **Terminal** on the Mac and paste:

   ```bash
   cd /path/to/research-workspace
   bash scripts/run_uav_pretrained_model_screen.sh setup
   ```

   The launcher requires branch `miguel/uav-preprocessing` and the exact
   existing Python/PyTorch environment. It explains the four isolated packages
   and asks for `INSTALAR`. Installation writes under ignored `outputs/` with
   `--target --no-deps --only-binary=:all:` and does not upgrade `.venv`.
   Hugging Face's optional Xet transport is omitted/disabled: verified direct
   HTTPS downloads are used. Setup checks each real architecture on zeros only,
   without downloading weights or running scientific inference.

2. After “Librerías listas”, launch the first experiment:

   ```bash
   bash scripts/run_uav_pretrained_model_screen.sh dinov3
   ```

   Read the model license/link and type `DESCARGAR` to authorize that specific
   weight download. It is pinned by immutable revision, exact size and full
   SHA-256. It uses safetensors, strict loading of every original weight and
   then removes the old classifier. No partial load or random fallback.

3. After `TERMINADO: dinov3`, launch:

   ```bash
   bash scripts/run_uav_pretrained_model_screen.sh convnextv2
   ```

4. After `TERMINADO: convnextv2`, launch:

   ```bash
   bash scripts/run_uav_pretrained_model_screen.sh lingbot
   ```

5. After the three finish, this read-only command verifies artifacts and
   regenerates the comparison without training or encoder inference:

   ```bash
   bash scripts/run_uav_pretrained_model_screen.sh compare
   ```

The individual weights are 86.4 / 114.6 / 86.4 MB, total 287.3 MB. No images are
uploaded. TLS hostname/certificate checks remain enabled; certifi supplies
trusted roots for the existing Mac Python. No credentials or token are required
for these public ungated pinned repositories; tokens are not stored.

Keep the Mac plugged in and the lid open. The shell uses `caffeinate -i` on
macOS. Run one command at a time, and do not train other models concurrently.
There is no automatic transition to another candidate and no wall-time cutoff.

If you interrupt a scientific run with **Control+C**, or see `DETENIDO` after
the experiment starts, preserve the files and request a review of the error.
Partial scientific retry/resume is refused. A completed candidate is reused
only after verifying predictions, feature order/cache, fold heads, curves,
provenance and recomputed metrics. It is never silently retrained. A global
file lock prevents two launchers from this block running at once.

Outputs, all local and ignored:

- `outputs/local_context/uav_pretrained_model_screen_seed17/comparison_es.md`:
  readable results and selection limitations.
- `comparison.csv` and `comparison.json`: ranking, full grouped metrics and safeguards.
- `models/<model>/loss_curves.png`, `metrics.json`, `predictions.json`.
- Per-fold epoch 30 head and scaler; frozen feature cache/provenance; console logs.
- `status.json`: latest progress; partial outputs remain available for diagnosis.

## Preparation validation

Offline preparation audits all 3,242 image/validity/target asset hashes, RGB
160 shape, invalid black fill, alpha rejection and class mapping. Five split
manifests and the frozen split audit are pinned. All sources/group IDs are
isolated and each sample is OOF once. Twenty source/class representatives use
the same samples across models; normalization round-trip is pixel-exact and
the ignored input sheet was visually reviewed.

Tests exercise source/group/final-event isolation, asset containment,
normalization, TRAIN-only feature statistics, frozen/eval model adapters,
mandatory/strict weights, deterministic fixed epoch 30 synthetic heads,
minority safeguards, partial-run refusal, interactive consent and TLS.
Alpha tests are also run. These artificial-feature/adapter tests are not
evidence of scientific model quality.

**Real timm packages and pretrained weights were not installed/downloaded by
the assistant.** Real-architecture checks happen during manually authorized
setup, and a strict real-weight R160 synthetic check happens before each
scientific extraction. Download and dependency compatibility therefore remain
unverified until those checks pass in Terminal. No timing or accuracy is invented.

Versionable files for this block: this protocol; the new config; the runtime;
the Python/shell launcher; one test file; additive registry entry. Ignored
preparation/continuity records are updated separately. No Git or deployment action.
