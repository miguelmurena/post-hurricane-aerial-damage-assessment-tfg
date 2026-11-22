# YOLOv8 UAV phase-11 P07 direct-control reuse

## Result

`Y8-UAV-P07-DIRECT` is closed by exact reuse of `Y8-UAV-B00`. No dataset was
rebuilt, no model was loaded, and no epoch was run.

This is a control-row closure, not evidence that direct resizing is the best
P07 strategy. UAV-P07 remains `PENDING`, and the provisional P06 input size
remains `Y8-UAV-R160`.

## Scientific question

The five development sources span approximately 3.08 to 12.70 cm/pixel. A
model may therefore use source-specific apparent scale as a shortcut instead
of learning damage evidence. P07 asks whether deterministic physical-GSD
normalization or train-only GSD variation improves robustness.

The direct row applies no physical-GSD normalization. It is the unchanged
reference against which the later P07 treatments are defined.

## Exact-equivalence evidence

The registered P07 row has mode `control`, canonical run
`Y8-UAV-B00`, and the same direct crop-to-model definition as the phase-11
reference. The audit reverified:

- the frozen 3,242-building population: 2,270 TRAIN and 972 VALIDATION across
  five sources;
- materialized-manifest SHA-256
  `293cacabf9978e5904e2541628346149037f6209e6658ce3135d3f994d6c2014`;
- the B00 runs for seeds 17, 29, and 43 and their scientific checks;
- 96×96 input, original released polygon, 0% context, RGB/255, and zero
  augmentation;
- UAV-P01 alpha validity, black invalid fill, ignored invalid targets, and
  rejection only above 50% polygon-invalid coverage;
- zero dark-RGB validity, auto-contrast, or median 3×3 preprocessing;
- zero Hurricane Laura references or source reads.

The common P06/P07 contact sheet shows the direct control on the same 20 TRAIN
examples. Its 3 cm and 2 cm columns are labelled as not frozen, so it is not
claimed as visual evidence for those future treatments.

Full machine-readable evidence is local at
`outputs/local_context/yolov8_uav_phase11_p07_direct/equivalence_audit.json`.

## Interpretation and limitations

The direct row introduces no new severe-class risk because it changes no
pixels or training behavior. The later GSD candidates can still erase fine
`major damage` or `destroyed` evidence through downsampling or create apparent
detail through upsampling, so they require their own visual, quantitative,
alpha, leakage, and cost gates.

R160 and P07-DIRECT have different roles. R160 is the provisional input
resolution selected by P06. P07-DIRECT is the preregistered B00-96 control for
isolating the historical P07 treatments. Reusing it does not reverse the R160
selection and does not select direct resizing for the P07 pipeline stage.

The historical 2–6 cm/pixel augmentation range also excludes the 12.70
cm/pixel Idalia source; that limitation remains frozen.

## Decision and next gate

- Row decision: `CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT`.
- P07 family decision: `PENDING`.
- Pipeline effect: none; retain R160 as the provisional P06 input resolution.
- Next possible row: `Y8-UAV-P07-GSD03`, only after separate authorization.

No timing epoch, scientific run, later P07 preparation, final-event access, or
external action is authorized by this closure.

## Reproduction

```bash
python3 -m unittest discover -s tests -p 'test_yolov8_uav_phase11_p07_direct.py'
```
