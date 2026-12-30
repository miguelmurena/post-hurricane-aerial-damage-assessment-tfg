# UAV preprocessing freeze: evidence and advisor-review rationale

**Decision ID:** `Y8-UAV-PREPROCESSING-FREEZE-v1`

**Date:** 2026-09-01

**Owner:** Miguel

**Status:** frozen development pipeline, awaiting research-advisor review

**Training performed for this freeze:** none

**Final-event access:** Hurricane Laura remains sealed, with zero references and zero source reads

## Executive conclusion

The selected UAV development pipeline is deliberately simple:

1. use alpha validity (`alpha > 0`), black-fill invalid RGB, ignore invalid
   target pixels, and reject a crop only when more than 50% of the building
   polygon is alpha-invalid;
2. use the original released polygon and its tight 0% context bounding box;
3. preserve aspect ratio and fit the crop into a 160x160 black square using
   bilinear RGB and nearest-neighbour alpha/mask interpolation;
4. use the native Ultralytics RGB/255 processor;
5. add no fixed-GSD stage, exterior masking, denoising, contrast transform,
   random augmentation, or DSM channel.

Only R160 has positive multi-seed evidence strong enough to change the model
input pipeline. Across paired seeds 17, 29, 43, 59 and 71, R160 improves the
primary equal-source macro F1 by **+0.04617** over B00-96, with a paired 95%
interval **[+0.02491, +0.06743]**. All five source means are positive, all
eight registered confirmation checks pass, mean `major damage` recall changes
by +0.00435, mean `destroyed` recall by +0.04667, and dangerous false negatives
fall by 3.8 on average.

This is a freeze of development choices, not a claim of final generalization.
The split keeps different buildings from the same five known orthomosaics in
both roles. Therefore the evidence supports paired comparisons within known
sources only; it does not establish transfer to a new source, flight, region,
or hurricane. Laura remains untouched until the advisor review is resolved and
the entire model, threshold and evaluation protocol are frozen.

## How to interpret the decisions

The term “discarded” would be too broad for every row. This review uses five
different evidence states:

- `KEEP`: passed the applicable registered evidence rule.
- `REJECT`: failed a registered rule, caused material harm, or was shown to be
  redundant.
- `OPERATIONAL SCOPE CLOSURE`: not proven universally inferior, but current
  evidence is too weak, unstable, incomplete or costly to justify further
  validation-driven testing before advisor review.
- `NOT AN ABLATION`: the row is exactly the control behavior.
- `BLOCKED`: required data are unavailable; no negative performance conclusion
  is claimed.

This distinction is important for A05 shadows, R256, alternative
normalization, polygon correction and DSM. They are not all scientific
`REJECT`s.

## Data and evaluation boundary

- Frozen population: 3,242 buildings; 2,270 TRAIN and 972 VALIDATION.
- Sources: five known UAV orthomosaics spanning Ian, Ida and Idalia.
- Classes: `no damage`, `minor damage`, `major damage`, and `destroyed`.
- Primary comparison metric: macro F1 averaged equally across sources.
- Safety checks: per-class recall, especially `major damage` and `destroyed`,
  plus dangerous false negatives.
- Segmentation checks: building coverage, missed-building rate, Dice,
  foreground mean IoU and mask mAP50-95.
- Candidate selection never read Hurricane Laura.

The source-balanced primary metric is preferred to pooled metrics because one
large or easy orthomosaic must not dominate the conclusion. A method can
therefore improve pooled macro F1 while still being excluded if it degrades
most sources or a severe class.

## Evidence supporting the retained steps

### UAV-P01: alpha validity — `KEEP`

The RGB-darkness heuristic is not a reliable missing-data detector in this
dataset. In the historical TRAIN audit, 144/414 crops (34.78%) contained more
than 1% valid dark pixels, while no building polygon exceeded the approved 50%
alpha-invalid rejection limit; the observed maximum was 47.26%. The alpha
channel directly represents raster validity and does not confuse shadows,
dark roofs or water with missing imagery.

The retained rule is therefore `alpha > 0`, black RGB for invalid pixels,
`IGNORE=255` for invalid target pixels, and rejection only when the invalid
fraction inside the building polygon is strictly greater than 0.50. Source:
`reports/preprocessing/uav_missing_data/summary.json`.

### UAV-P06: R160 — `KEEP`

R160 is the only image-size change with completed five-seed confirmation:

| Evidence versus B00-96 | Result |
|---|---:|
| Mean equal-source macro F1 delta | +0.04617 |
| Paired 95% interval | [+0.02491, +0.06743] |
| Mean major recall delta | +0.00435 |
| Mean destroyed recall delta | +0.04667 |
| Mean dangerous-FN delta | -3.8 |
| Sources with positive mean delta | 5/5 |
| Registered confirmation checks | 8/8 pass |

This supports the narrow claim that retaining more pixels from each crop helps
the current YOLO model on the five known sources. It should not be described
as “improving photo quality” in general; it increases model input resolution
after crop extraction.

Source: `reports/yolov8_uav/Y8-UAV-R160/five_seed_confirmation.json`.

## Evidence for each excluded or closed family

### UAV-P00: dark-RGB invalid-image filtering — `REJECT`

On the complete YOLO population, the rule would exclude 17/3,242 buildings
(0.52%): nine `no damage`, four `minor`, three `major`, and one `destroyed`.
Four belong to fixed VALIDATION and 14/17 come from San Carlos, so the filter
is source-concentrated and would remove real severe examples. Together with
the historical finding that valid dark pixels are common, this shows that RGB
darkness is not a validity signal. Alpha validity is retained instead.

Sources: `reports/preprocessing/uav_missing_data/summary.json` and
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/pretraining_inventory.json`.

### UAV-P02: global auto-contrast — `REJECT`

The YOLO seed-17 repeat changed 891/972 validation images but produced
equal-source macro F1 -0.00102, pooled macro F1 -0.05345, major recall
-0.12319 and 17 additional dangerous false negatives. Only one of five sources
improved; the source deltas ranged from -0.09601 to +0.22761. This is evidence
of source-specific remapping rather than robust correction. The historical
small-CNN rejection is therefore retained.

Source:
`reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/comparison_to_b00_seed17.json`.

### UAV-P03: median 3x3 denoising — `REJECT`

Median filtering changed all 972 validation images. Equal-source macro F1
changed -0.00368, major recall -0.11594 and dangerous false negatives +16;
coverage and Dice also fell by 0.00720 and 0.00772. Only two of five sources
were non-negative. The damage task depends on fine roof edges, debris and
texture, so smoothing has both a plausible failure mechanism and measured
minority-class harm.

Source: `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/comparison_to_b00_seed17.json`.

### UAV-P04: ROI context and exterior mask — keep 0% context; close the grid

Three independent bodies of evidence favor the tight crop:

1. The historical ROI study executed 294 runs and found no stable margin
   winner across subsets, directions and seeds. A focused 15-run tie-break
   selected 0% after its reliability rule, even though +12.5% had the highest
   raw mean.
2. At R160, +10% context over seeds 17/29/43 gives mean equal-source macro F1
   -0.00722 versus R160, only 1/3 paired wins, and negative mean deltas on
   Kennedy and Ft Myers. Coverage, Dice, foreground IoU and mask mAP are all
   essentially flat to slightly negative.
3. Black exterior masking gives seed-17 equal-source macro F1 -0.00389 and a
   -0.05777 Kennedy source delta. Its segmentation gains do not establish a
   classification benefit.

The +12.5% R160 row used only two owner-authorized seeds and could not apply
the registered three-seed rule. It is not evidence that every margin is bad.
The operational reason to stop is that a 0–50% margin sweep after seeing many
validation results would become validation-driven hyperparameter search
without a new mechanism.

Sources: `reports/preprocessing/uav_p04_classifier/summary.json`,
`reports/preprocessing/uav_p04_tiebreak/summary.json`,
`reports/yolov8_uav/Y8-UAV-COMBO-M10-R160/three_seed_comparison_and_interaction.json`,
and `reports/yolov8_uav/Y8-UAV-P04-MASK/comparison_to_b00_seed17.json`.

### UAV-P05: polygon alignment and deterministic buffer — operational closure

The alignment problem is real. In 207 historical TRAIN buildings, 157
(75.85%) lost more than 1% of corrected building area under the released
polygon, 19 (9.18%) lost more than 10%, and median centroid displacement was
30.26 pixels. A 10% buffer recovered 147/157 affected cases (93.63%), still
below the 95% target.

The paired historical classifier also rejected both candidates. The manual
correction changed equal-event macro F1 by +0.0184 with a confidence interval
crossing zero, won 2/3 seeds and reduced destroyed recall by 0.0507. The +10%
buffer changed the primary metric by -0.0159, won only 1/3 seeds and reduced
destroyed recall by 0.1268.

The correction vectors are additionally manually supplied oracle metadata,
not a transform available for an unknown orthomosaic. In the current
five-source inventory they cover only three sources and 1,680/3,242
buildings. The 10% buffer is also exactly the already closed +10% context
treatment. Therefore the pipeline keeps the original polygon for uniform
applicability. This does not prove that better automatic alignment could not
help.

Sources: `reports/preprocessing/uav_p05_polygon_alignment/summary.json` and
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/pretraining_inventory.json`.

### UAV-P06 alternatives: R256 and larger inputs — R160 selected

R256 is the strongest non-selected candidate and should be presented honestly.
Against B00-96, its three-seed mean primary delta is +0.05260 with 3/3 wins and
5/5 positive source means. Against the selected R160 control, however, its
increment is only +0.00600, with 2/3 wins and 3/5 non-negative sources. Ft
Myers and Steinhatchee fall by -0.02837 and -0.02810. Coverage, Dice and
foreground IoU change -0.00720, -0.00789 and -0.00838. Its measured timing
projects 192.73 minutes for 30 epochs.

Thus R256 is not a formal “no-benefit” reject. It is an operational choice to
prefer the confirmed R160 point because R256's incremental gain is small,
source-heterogeneous, not five-seed confirmed, slightly worse for segmentation
and materially more expensive. The historical geometry audit found increasing
upsampling at 512/768, while none of 256/384/512/768 improved the small-CNN
primary mean; their phase-11 conservative cost projections were also much
higher.

Sources: `reports/yolov8_uav/Y8-UAV-P06-R256/three_seed_comparison.json` and
`reports/yolov8_uav/Y8-UAV-P06-R256/timing_epoch.json`.

### UAV-P07: fixed GSD — reject the tested GSD03-R160 implementation

The five sources span 3.0847–12.7000 cm/pixel, so fixed physical scale was a
reasonable hypothesis. The full-population audit then revealed that the
registered implementation does not change final physical scale: after the
native crop is rendered at 3 cm/pixel, the same crop is fitted back to the
same R160 content dimensions. Across all 3,242 buildings, final physical-scale
delta, geometry changes, label changes and validity changes are all exactly
zero.

The extra stage still changes every image through double interpolation:
57.55% of RGB pixels change on average, with mean absolute difference
0.833/255. The candidate is therefore redundant interpolation, not physical
normalization, and was rejected without training. This does not reject every
possible fixed-footprint design; such a design would change crop geometry or
context and would be a new candidate.

Source:
`reports/yolov8_uav/Y8-UAV-P07-GSD03-R160/no_training_audit.json`.

### UAV-P08: normalization — native RGB/255 retained; alternatives scope-closed

The exact Ultralytics pretrained processor converts RGB to floating point and
divides by 255. The direct RGB/255 row is therefore the control, not a new
candidate. TRAIN-only UAV statistics were measured over 16,763,314 pixels:
mean [0.52755, 0.53132, 0.52232], standard deviation [0.25345, 0.25480,
0.26572].

ImageNet or UAV mean/std standardization was not trained and cannot be called
empirically rejected. It is scope-closed because it would change the input
distribution seen by the pretrained YOLO weights without a measured
normalization failure. It remains a legitimate advisor question if a future
experiment also reconsiders pretraining or performs domain-adaptive
normalization.

Source: `docs/preprocessing/yolov8_uav_phase11_p08_rgb255.md`.

### UAV-P09: exterior treatment — unchanged context retained

Black exterior is the P04 mask already closed above. The tested 50%
attenuation produced primary +0.01259, below the registered strong-improvement
boundary +0.01943. It improved destroyed recall +0.08889 and segmentation,
but major recall fell -0.09420 and dangerous false negatives increased by
five. Source deltas were mixed, including Kennedy -0.04340 and Ft Myers
-0.00301.

Mean-fill and blur-only exterior rows were not scientifically trained. They
are scope-closed, not empirically rejected, because the two tested exterior
treatments did not show a safe classification advantage and no stronger
dataset-specific failure mechanism justifies expanding the exterior grid.

Source:
`reports/yolov8_uav/Y8-UAV-P09-ATTENUATED/comparison_to_b00_seed17.json`.

### UAV-A01: flips and rotations — `REJECT`

H/V flips received the strongest augmentation confirmation. Over five paired
seeds they have mean primary +0.01843, major recall +0.03768, destroyed recall
+0.01111 and dangerous false negatives -7. However, the preregistered 95%
interval is [-0.00061, +0.03747], crossing zero, so 7/8 checks pass and the
formal decision is `REJECT`. The positive safety and segmentation signals are
preserved; they were not erased after the failed gate. Instability is visible
in seed 59, where major recall fell -0.09420 and dangerous false negatives rose
by 18, and in seed 71, where Kennedy fell -0.06632.

ROT3 over three seeds has mean primary -0.00070, only one of five non-negative
source means, destroyed recall -0.00741, dangerous false negatives +1.67 and
Dice -0.02138. It remains formally inconclusive but operationally closed.
Continuous rotations of +/-15 and +/-40 degrees failed polygon-retention gates
before training. No geometric augmentation is retained.

Sources:
`reports/yolov8_uav/Y8-UAV-A01-FLIPS-HV-R160/five_seed_confirmation.json` and
`reports/yolov8_uav/Y8-UAV-A01-ROT3-R160/three_seed_comparison.json`.

### UAV-A02: brightness and contrast — `REJECT`

The five-seed historical finalist improved mean equal-event macro F1 by
+0.02717 and won 4/5 paired seeds, but its 95% interval
[-0.03326, +0.08760] crosses zero. Major recall improved +0.09524 while
destroyed recall fell -0.08874, failing the 0.05 severe-class guardrail. The
registered rule therefore selects no photometric augmentation.

Source:
`reports/preprocessing/uav_a02_photometric_augmentation/summary.json`.

### UAV-A03: translation and adaptive crop — `REJECT`

In the historical screen, safe +/-5% translation won 2/3 seeds but lost one,
making the registered all-five-seed win requirement unreachable; +/-10%
failed geometry before training. The later R160 crop 90 test is directly
negative: primary -0.06246, destroyed recall -0.13333, Dice -0.05986,
foreground IoU -0.07668 and mask mAP50-95 -0.11586. It improved major recall,
but failed the destroyed safeguard and harmed four of five sources.

Sources: `reports/preprocessing/uav_a03_translation_augmentation/summary.json`
and
`reports/yolov8_uav/Y8-UAV-A03-CROP90-R160/seed17/comparison_to_r160_seed17.json`.

### UAV-A04: zoom and resolution degradation — `REJECT`

Centered zoom +/-10% and +/-20% failed geometry gates. Safe +/-5% zoom raised
three-seed macro F1 from 0.40039 to 0.40713, but lost one paired seed, reduced
destroyed recall from 0.32684 to 0.31475, and reduced small-building macro F1
from 0.11667 to 0.10556. Train-only 0.75–1.00 resolution degradation reduced
macro F1 to 0.39601. These results also conflict with the stronger finding
that retaining more input detail through R160 is beneficial.

Source:
`reports/preprocessing/uav_a04_zoom_resolution_augmentation/summary.json`.

### UAV-A05: synthetic shadow — operational closure, not formal `REJECT`

The single R160 seed is mixed. Primary falls -0.01129, Ft Myers -0.08545,
coverage -0.03704 and Dice -0.03354. Conversely, major recall rises +0.05072,
destroyed recall +0.03333 and dangerous false negatives fall by ten. This is
the clearest unresolved safety-oriented candidate.

Seeds 29/43 would answer whether that severe-class signal is stable, but they
would not be a neutral continuation: they spend more validation budget after
seeing the favorable safety result. Miguel approved closing the current queue
without them so the question can be discussed with the advisor first. The
scientific one-seed label remains `NEEDS FULL DATA — INCONCLUSIVE`.

Source:
`reports/yolov8_uav/Y8-UAV-A05-SHADOW10-25-R160/seed17/comparison_to_r160_seed17.json`.

### UAV-A07: mild Gaussian noise — operational `REJECT`

Gaussian sigma 2/255 gives a large primary deterioration of -0.02336. Four of
five sources are negative, including Kennedy -0.05370 and Ft Myers -0.08455.
Small segmentation improvements (Dice +0.00724) do not compensate for the
source-balanced classification loss. No later seed was run.

Source:
`reports/yolov8_uav/Y8-UAV-A07-GAUSSIAN-R160/comparison_to_r160_seed17.json`.

### UAV-M01: DSM height/slope — `BLOCKED`, not rejected

The local inventory contains zero matched DSM files for all five RGB sources.
Adding DSM is a modality change with missing-modality and deployment
consequences, not a simple RGB preprocessing step. It requires matched data
and a separate protocol. No download or external access is authorized.

Source:
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/pretraining_inventory.json`.

## Adjacent result that is not image preprocessing

`Y8-UAV-A06-BALANCED-R160` changes training sampling, not pixels. Its seed-17
primary delta is -0.03305; major recall rises +0.14493 and dangerous false
negatives fall by 20, but destroyed recall falls -0.03333, Dice -0.02613 and
three of five sources are negative. It remains outside the preprocessing
freeze and should be discussed later as a loss/sampling strategy.

## Strongest challenges to raise with the research advisor

1. **Is R160 sufficient, or should R256 receive five-seed confirmation?** R256
   is strong versus B00 but only marginal and heterogeneous versus R160. Ask
   whether the extra resolution/cost is scientifically worthwhile before the
   final event is opened.
2. **Should A05 receive seeds 29/43 because of its safety signal?** Its global
   and segmentation results are negative, but severe recall improves. Ask
   whether operational safety should justify a separate preregistered
   objective rather than the current primary metric.
3. **Should the flips rule be revisited prospectively?** Flips fail the frozen
   interval gate by only 0.00061 at the lower bound and improve average severe
   metrics. The current `REJECT` must stand for this experiment, but the
   advisor may recommend a new protocol or a different primary endpoint for
   future work.
4. **Is original-polygon cropping defensible despite measured alignment
   errors?** Corrections are incomplete and unavailable for new sources. Ask
   whether alignment should be a separate automatic localization stage or a
   limitation rather than a preprocessing ablation.
5. **Is native RGB/255 the right default for transfer learning?** Alternative
   normalization was not empirically tested. Ask whether changing
   normalization also requires adapting or retraining the pretrained input
   stem.
6. **Is the within-source split adequate for any publication claim?** The
   paired comparisons are valid for selecting among these candidates on known
   sources, but absolute performance is optimistic. Ask what additional
   development events or source-held-out design is required before touching
   Laura.
7. **Should DSM remain future work?** There is no matched local DSM. Ask
   whether acquiring it is central enough to justify a separate multimodal
   study.

## Proposed wording for the advisor discussion

> We froze a conservative RGB pipeline because R160 was the only preprocessing
> change with a positive five-seed, source-balanced confidence interval and no
> severe-class regression. Other tested steps were excluded for one of four
> reasons: measured harm or instability, exact redundancy, incomplete
> deployment availability, or insufficient evidence to justify further
> validation-driven search. We are not claiming that every excluded method is
> universally ineffective. Before final-event evaluation, we want advice on
> whether R256, shadow augmentation, flips, automatic alignment, normalization
> or DSM merits a separately preregistered exception.

## Exact next gate

No further timing epoch, scientific run, repeat, dataset remap, external data
access or Laura access is authorized by this freeze. The next action is advisor
review. Any exception requires a new explicit decision and must be registered
before execution.
