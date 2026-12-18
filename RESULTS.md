# Results

## Scientific evidence

Comparative scientific results are pending a complete, predefined evaluation. No measured improvement over a reference method, independent cross-scroll generalization, or recovered readable text is claimed in this release candidate.

Future results will report the within-tile ROC AUC primary endpoint, matched reference comparisons, pooled AP, tile-constant pooled AP, within-tile AP lift, eligible tile counts, ink prevalence and uncertainty. Evaluation conditions and material limitations will accompany any reported comparison.

## Software verification

The reference implementation passed the following functional checks on the tested CPU environment.

| Check | Result |
|---|---|
| Depth selection, label/mask separation, tied predictions and masked loss | 3 regression tests passed |
| Synthetic preparation, training, inference and evaluation workflow | Passed |
| Checkpoint continuation compared with uninterrupted two-step synthetic training | Model and optimizer states equal bitwise |
| Reference model implementation parity with compatible weights on a permissible CT tile | Logits equal bitwise |

These are software verification results. The synthetic demonstration carries no scientific performance interpretation, and implementation parity does not measure discrimination or cross-scroll generalization.

See [Methodology](METHODOLOGY.md) for metric definitions and [Reproducibility](REPRODUCIBILITY.md) for running the software checks.
