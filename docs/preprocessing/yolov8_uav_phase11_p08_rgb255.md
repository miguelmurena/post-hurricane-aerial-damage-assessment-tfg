# YOLOv8 UAV phase-11 P08 RGB/255 control reuse

## Result

`Y8-UAV-P08-RGB255` is closed by exact reuse of `Y8-UAV-B00`. No dataset was
rebuilt, no model was loaded, and no epoch was run.

This is a control-row closure, not evidence that RGB/255 is the best P08
normalization. UAV-P08 remains `PENDING`, and the provisional P06 input size
remains `Y8-UAV-R160`.

## Scientific question

The five UAV development sources differ in acquisition conditions, colour,
exposure, and event. If model inputs are normalized differently from the
preprocessing expected by the pretrained backbone, the feature distributions
can shift and transfer learning can weaken. P08 asks whether the current
native scaling, ImageNet mean/std, TRAIN-only UAV statistics, or the exact
processor distributed with the selected backbone gives the most robust
result.

The RGB/255 row introduces no treatment. It is the unchanged native
Ultralytics reference against which later P08 treatments are defined.

## Exact-equivalence evidence

The registered P08 row has mode `control`, canonical run `Y8-UAV-B00`, and the
same RGB/255 definition as the phase-11 reference. The audit reverified:

- the frozen 3,242-building population: 2,270 TRAIN and 972 VALIDATION across
  five sources;
- materialized-manifest SHA-256
  `293cacabf9978e5904e2541628346149037f6209e6658ce3135d3f994d6c2014`;
- the B00 runs for seeds 17, 29, and 43 and all of their scientific checks;
- the pinned Ultralytics 8.4.104 operation
  `batch["img"] = batch["img"].float() / 255`, with no ImageNet mean/std;
- 96x96 input, original released polygon, 0% context, and zero augmentation;
- UAV-P01 alpha validity, black invalid fill, ignored invalid targets, and
  rejection only above 50% polygon-invalid coverage;
- zero dark-RGB validity, auto-contrast, or median 3x3 preprocessing;
- zero Hurricane Laura references or source reads.

RGB/255 changes the numeric tensor range but does not introduce a new
display-space image treatment. The exact visual control is therefore the
already approved 20-example B00 contact sheet from phase 7; no visual claim is
made for the still-unprepared ImageNet or TRAIN-UAV candidates.

Full machine-readable evidence is local at
`outputs/local_context/yolov8_uav_phase11_p08_rgb255/equivalence_audit.json`.

## Interpretation and limitations

This control adds no severe-class risk because it is exactly the preprocessing
already used by B00. Later mean/std candidates can reweight subtle roof,
debris, shadow, and colour cues relevant to `major damage` and `destroyed`.
They also turn black padding and alpha-invalid black fill into nonzero
standardized values unless the implementation deliberately handles that
effect. Each candidate therefore needs its own implementation, visual,
alpha, leakage, minority-class, and cost gates.

R160 and P08-RGB255 have different roles. R160 is the provisional input
resolution selected by P06. P08-RGB255 is the preregistered B00-96 control for
isolating the historical normalization treatments. Reusing it does not reverse
the R160 selection and does not yet select a normalization for the final
pipeline.

The existing local-code audit also shows that the separately registered
`Y8-UAV-P08-YOLOPROCESSOR` row is equivalent to RGB/255. That evidence remains
valid, but the row is not closed here because phase 11 allows only one logical
candidate per chat.

## Decision and next gate

- Row decision: `CLOSED_BY_EXACT_CONTROL_REUSE_NO_NEW_TREATMENT_EFFECT`.
- P08 family decision: `PENDING`.
- Pipeline effect: none; RGB/255 remains the registered control and R160
  remains the provisional P06 input resolution.
- Next possible row: `Y8-UAV-P08-IMAGENET`, only after separate authorization.

No timing epoch, scientific run, later P08 preparation, final-event access, or
external action is authorized by this closure.

## Reproduction

```bash
python3 -m unittest discover -s tests -p 'test_yolov8_uav_phase11_p08_rgb255.py'
```
