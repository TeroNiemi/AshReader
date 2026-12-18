# Methodology

## Problem formulation

Given a surface-aligned CT volume \(V\) with 65 sampled depths and a 128 × 128 surface plane, the reference method estimates an ink probability for every surface pixel. Supervision consists of binary ink labels \(Y\) and a binary validity mask \(M\). Only CT intensities enter the model.

## Reference model

The input consists of zero-based depths 8 through 55 inclusive (48 channels). For each tile the model subtracts the mean over depth and spatial dimensions and divides by the sample standard deviation clamped below at one. A compact U-Net-like encoder–decoder uses 3 × 3 convolutions, four-group normalization, SiLU activations, two max-pooling stages, nearest-neighbor upsampling and skip connections. Channel widths are 24, 48 and 96 in the encoder. A 1 × 1 convolution emits one logit per pixel, converted to probability with a sigmoid.

![Reference model architecture](assets/architecture.svg)

## Optimization

The reference recipe uses AdamW with explicitly configured learning rate, gradient clipping and masked binary cross-entropy plus a soft Dice penalty. For logits \(z\), the masked probability is \(p=M\sigma(z)\). The loss is

\[
\mathcal L = \frac{\sum M\,\mathrm{BCEWithLogits}(z,Y)}{\max(1,\sum M)} + \lambda\left(1-\frac{2\sum pY+1}{\sum p+\sum MY+1}\right).
\]

Training uses explicitly enumerated cohorts and equally sized samples from each cohort per optimizer step. Seeded depth jitter and horizontal/vertical flips are applied jointly to CT and supervision as appropriate. Evaluation uses the fixed depth window without augmentation.

## Evaluation

- **Primary — mean within-tile ROC AUC:** equally weight all tiles whose valid pixels include both classes. Tie-aware AUC is calculated per tile.
- **Within-tile AP lift:** mean per-tile average precision minus the tile's masked ink prevalence, over the mixed-class tiles.
- **Pooled AP:** average precision over all masked pixels across all eligible input tiles, including single-class tiles.
- **Tile-constant AP:** pooled AP after replacing each tile's predictions with their masked mean. This measures the extent to which the pooled ranking can reflect between-tile variation.
- **Supporting statistics:** median within-tile AUC, fraction of mixed tiles with AUC above 0.5, mixed and total tile counts, valid pixel count and pooled prevalence.

Comparative inference requires identical tile eligibility and evaluation conditions, matched optimization budgets and sampling streams where appropriate, multiple seeds, and respect for spatial correlation. A held-out scroll must be excluded from fitting and method selection to support a cross-scroll generalization claim.
