# UAV-A02 Photometric Augmentation

## Experiment

**Registry ID:** UAV-A02  
**Final status:** `COMPLETE — REJECT`  
**Selected configuration:** no brightness, contrast, gamma, or saturation
augmentation

## Objective and hypothesis

The experiment tested whether mild train-only illumination and color changes
help a building-damage classifier generalize across UAV flights with different
sunlight, exposure, contrast, and color response.

The hypothesis was dataset-specific. On fixed TRAIN-30%, Hurricane Ian and
Hurricane Ida differed in mean luminance (0.5301 versus 0.5798), luminance
standard deviation (0.2386 versus 0.1902), and mean saturation (0.0432 versus
0.0924). Very dark valid pixels were also more common in Ian (6.90%) than Ida
(0.01%). Because each TRAIN event is represented by one orthomosaic, these
figures establish a source/event illumination difference but cannot separate
the event effect from the orthomosaic effect.

The registered ±10% ranges were intentionally mild. Stronger transformations
were not added because they could erase roof, debris, and material cues rather
than simulate plausible flight variation.

## Approved protocol

Miguel approved a TRAIN-30%-only exception on 2026-08-02. TRAIN-10% and
TRAIN-20% were not run. This reduced redundant computation and retained the
same boundary used by UAV-P06 and UAV-A01, but removed learning-curve evidence
across subset sizes.

| Role | Buildings | Orthomosaics | Events |
|---|---:|---:|---|
| Fixed TRAIN-30% | 207 | 2 | Ian and Ida |
| Fixed development evaluation | 331 | 2 different orthomosaics | Ian and Ida |

The reused leakage audit had zero overlap in sample ID, building ID,
orthomosaic/flight/sequence surrogate, exact-duplicate group, and pHash≤6
perceptual-duplicate group. All four sources came from the official CRASAR
`Train` partition. No internal-test row, official-Test source, or reserved
final event was read.

The following remained fixed:

- UAV-P01 alpha validity and black fill;
- UAV-P04 original 0% building bounding box;
- UAV-P05 original polygon without correction or added buffer;
- UAV-P06 96×96 aspect-preserving padded-bilinear RGB input;
- `SmallDamageCNN`, class-weighted cross-entropy, AdamW, 25 epochs, batch size
  16, no scheduler, and final-epoch evaluation;
- normalization `uint8 / 127.5 - 1.0`, after augmentation and pending UAV-P08.

Historical no-augmentation runs were reused only after byte-identical input
rendering and complete configuration equivalence passed.

## Transform definition and validity protection

The cumulative variants were:

1. none;
2. brightness factor sampled uniformly from 0.9–1.1;
3. brightness plus contrast factors from 0.9–1.1;
4. the previous transforms plus gamma from 0.9–1.1;
5. the previous transforms plus saturation from 0.9–1.1.

Every active parameter was sampled once per training appearance. A deterministic
hash of parameter, seed, epoch, and sample ID made every draw reproducible.
Nested variants shared the same draws for parameters they had in common, so
adding contrast did not also change the brightness draw. The fixed order was
brightness, contrast, gamma, then saturation.

Contrast was centered on mean valid-pixel luminance. Alpha-invalid pixels and
symmetric square padding were excluded from this statistic and restored to
black after every transform. Valid black roofs or shadows remained valid; RGB
darkness was never used as a missing-data detector.

Across the five-seed brightness-plus-contrast confirmation, 97.51% of valid
pixels changed on average. Newly clipped high channel values averaged 1.38%
and newly clipped low values averaged 0.05%. Every invalid/padding pixel
remained black.

The raw image comparison used the same eight TRAIN-30% buildings across all
variants and remains local and ignored at:

```text
outputs/local_context/uav_a02_photometric_augmentation/UAV-A02_visual-comparison.png
```

No source UAV image was added to version control.

## Three-seed screen

The screen used paired seeds 17, 29, and 43. The primary metric gave Ian and
Ida equal weight.

| Variant | Macro F1 | Paired Δ macro F1 [95% CI] | Balanced accuracy | Major recall | Destroyed recall | Ordinal MAE | Seed wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 0.4004 | Reference | 0.4615 | 0.5381 | **0.3268** | 0.6784 | — |
| Brightness | 0.4012 | +0.0008 [−0.0938, +0.0955] | **0.4847** | **0.6413** | 0.3151 | **0.6469** | 2/3 |
| Brightness + contrast | **0.4031** | +0.0027 [−0.0754, +0.0808] | 0.4778 | 0.6079 | 0.2989 | 0.6503 | 2/3 |
| + gamma | 0.3900 | −0.0104 [−0.0896, +0.0688] | 0.4655 | 0.6032 | 0.3454 | 0.6839 | 1/3 |
| + saturation | 0.4027 | +0.0023 [−0.0792, +0.0838] | 0.4762 | 0.6048 | 0.3072 | 0.6647 | 1/3 |

Brightness and brightness plus contrast passed the preregistered screen.
Brightness plus contrast had the larger mean paired macro-F1 difference and
was the only finalist promoted to seeds 59 and 71. Gamma had a negative mean
difference. Saturation failed the required two seed wins. No extra candidate
was trained.

## Five-seed confirmation

| Metric | None | Brightness + contrast | Paired difference [95% CI] |
|---|---:|---:|---:|
| Equal-event macro F1 | 0.3811 | **0.4083** | +0.0272 [−0.0333, +0.0876] |
| Weighted F1 | 0.4199 | **0.4552** | +0.0353 [−0.0546, +0.1252] |
| Balanced accuracy | 0.4455 | **0.4765** | +0.0310 [−0.0155, +0.0775] |
| Ordinal MAE ↓ | 0.7244 | **0.6493** | −0.0751 [−0.2049, +0.0548] |
| Major recall | 0.5200 | **0.6152** | +0.0952 [−0.0442, +0.2346] |
| Destroyed recall | **0.3734** | 0.2846 | −0.0887 [−0.2668, +0.0893] |

Brightness plus contrast improved the mean macro F1 in both event aggregates:
Ian increased from 0.3747 to 0.4267 and Ida from 0.3875 to 0.3898. However,
the paired macro-F1 interval included zero, the candidate lost one of five
paired seeds, and destroyed recall dropped by 8.87 percentage points, beyond
the preregistered five-point guardrail.

### Five-seed per-class results

| Class | Configuration | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| No damage | None | 0.5959 | 0.7112 | 0.5900 |
| No damage | Brightness + contrast | 0.5761 | **0.7696** | **0.6211** |
| Minor damage | None | **0.4220** | 0.1774 | 0.2178 |
| Minor damage | Brightness + contrast | 0.3778 | **0.2365** | **0.2610** |
| Major damage | None | 0.2710 | 0.5200 | 0.3301 |
| Major damage | Brightness + contrast | **0.3126** | **0.6152** | **0.3898** |
| Destroyed | None | 0.5091 | **0.3734** | **0.3865** |
| Destroyed | Brightness + contrast | **0.6242** | 0.2846 | 0.3611 |

The confusion matrices show the tradeoff directly: brightness plus contrast
improved major-damage recognition but moved more destroyed buildings into the
major-damage prediction.

## Independent validation

Final validation independently recalculated 418 metric values from 6,289 raw
per-building predictions across 19 payloads. The maximum absolute difference
was 3.43×10⁻⁸ with a 1×10⁻⁷ tolerance. Probability normalization, predicted
classes, paired initialization, fixed counts, leakage controls, unaugmented
evaluation, and invalid-pixel preservation all passed.

## Final decision

**`REJECT` UAV-A02 photometric augmentation.** Retain no random brightness,
contrast, gamma, or saturation changes in the current UAV pipeline.

The illumination difference is real enough to justify the controlled test,
but the tested augmentation did not provide a consistent benefit that was
safe for the minority severe classes. The mean gain from brightness plus
contrast is not sufficient to accept a treatment whose confidence interval
includes zero and whose destroyed recall violates the predefined guardrail.

This result applies to the registered mild cumulative variants, fixed
TRAIN-30%, four development orthomosaics from two events, and the frozen
scratch CNN. It does not prove that every future pretrained architecture or a
future dataset with more flights will rank photometric augmentation the same
way. Reopening UAV-A02 requires a new dataset-specific hypothesis rather than
silently changing the ranges or application probability.

## Evidence

- `scripts/run_uav_a02_photometric_augmentation_experiment.py`
- `tests/test_uav_a02_photometric_augmentation_experiment.py`
- `reports/preprocessing/uav_a02_photometric_augmentation/summary.json`
- `reports/preprocessing/uav_a02_photometric_augmentation/final_validation.json`
- `reports/preprocessing/uav_a02_photometric_augmentation/illumination_summary.csv`
- `reports/preprocessing/uav_a02_photometric_augmentation/screen_variant_comparison.csv`
- `reports/preprocessing/uav_a02_photometric_augmentation/final_variant_comparison.csv`
- `reports/preprocessing/uav_a02_photometric_augmentation/final_paired_differences.csv`
- `docs/assets/uav-preprocessing/UAV-A02_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A02_confusion-matrix.png`

Raw prediction payloads remain under the ignored `raw_runs/` directory. No
GeoTIFF, source annotation, crop collection, model weight, checkpoint,
credential, or source-image figure is stored in version control.
