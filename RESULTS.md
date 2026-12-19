# Results

## Scientific evidence

### Reference control on the development region

The fixed-depth reference was evaluated on a previously used spatial region of PHerc. 139. Comparative training used the Paris 4 and PHerc. 1667 cohorts, a common reference initialization, matched sample/augmentation streams, three seeds and 5,184 training examples per seed at the primary endpoint. The evaluation included 43 mixed-class tiles and 1,124,613 masked pixels with ink prevalence 0.511444. The region was excluded from training but has informed prior development decisions.

| Reference control | Mean within-tile AUC | Pooled AP | Tile-constant AP | AP lift |
|---|---:|---:|---:|---:|
| Reference initialization | 0.536632 | 0.618549 | 0.630174 | 0.041190 |
| Matched reference retraining (three-seed mean) | 0.536958 | 0.627377 | 0.641537 | 0.043914 |

The retrained reference's AUC seed SD was 0.000841. Tile-constant pooled AP exceeds model pooled AP for both controls, emphasizing the need for within-tile localization metrics.

![Reference evaluation](assets/development_reference.svg)

A completed matched comparison of alternative depth coverages did not meet the predeclared promotion criterion of at least +0.01 paired mean within-tile AUC, consistent gains across seeds and no material deterioration in secondary metrics. The fixed 48-channel reference remains the release candidate. This is a development result without independent cross-scroll validation or evidence of recovered readable text. Exact trained weights, cohort manifests and benchmark configuration are pending separate provenance and distribution review; the included from-scratch software recipe does not reproduce this initialized comparison on its own.

A subsequent fixed-budget comparison with three fresh seeds and 1,728 training examples per seed examined learned static and input-conditioned depth weights against an ungated 65-channel control. Expanded depth coverage again produced a small paired mean AUC gain of 0.006787 against the matched 48-channel control. Learned depth weighting did not improve the ungated control or meet the predeclared +0.01 promotion criterion. This finding applies to the tested gate design and training budget. It does not establish that all adaptive depth mechanisms are ineffective. The fixed-depth software candidate remains unchanged, and the two training budgets are reported separately.

A capacity-matched residual-feature comparison with three further fixed seeds examined local spatial contrast, axial differences and directional texture residuals, while retaining the original CT channels. None met the +0.01 paired AUC promotion threshold against the duplicate-input control, and none improved the original matched 48-channel reference on the development check split. Additional input channels alone changed performance, so a capacity-matched control is important for interpreting these methods. These findings are scoped to the tested initialization, feature definitions and budget.

A fresh-initialization factorial comparison also tested locally standardized depth profiles transformed into axial cosine coefficients, with and without explicit ranking of nearby oppositely labeled pixels. With 3,456 training examples per seed and two fixed seeds, the combined method did not surpass its capacity-matched ranking control on the reused development check region. The tested objective and representation are therefore excluded from the reference release. This result is specific to the tested sampling, feature definitions and optimization budget.

### Coordinate-free pixel-profile development screen

A separate fresh-initialization comparison used a balanced sampled-pixel objective, with 1,728 training tiles per seed and two fixed seeds. A small per-pixel MLP using duplicated raw 65-depth profiles achieved the descriptive check result below. The matched U-Net used the same training tile and sampled-pixel stream. The representation, input depth coverage and architecture differ, so this contrast does not isolate a single causal change.

| Model | Parameters | Check AUC (mean) | Check pooled AP | Check AP lift | Search AUC (mean) |
|---|---:|---:|---:|---:|---:|
| Matched U-Net control | 275,737 | 0.548584 | 0.539346 | 0.058064 | 0.503709 |
| Raw-profile pixel MLP control | 10,689 | 0.567211 | 0.488727 | 0.060080 | 0.485875 |

The paired check AUC gain was +0.018627, positive in both seeds. However, pooled AP declined by 0.050619, search-region AUC fell below 0.50, and the exploratory spatial intervals did not consistently exclude zero. The primary local-relative profile alternatives did not meet their fixed promotion criterion. This selected descriptive maximum is a development finding requiring further controlled evaluation; it does not establish a generalizable improvement. The fixed-depth software candidate remains unchanged.

The raw pixel MLP was also tested in a separate two-direction, fresh-initialization transfer comparison against the same sampled-pixel U-Net control and a learned axial patch-pooling MLP. Patch pooling applies shared filters to depth windows and aggregates their responses across depth positions; it retains the raw CT profile and has 10,899 parameters. Both folds used the fixed 256-tile subsets, two new seeds, and 1,728 training tiles per model.

| Held-out cohort | U-Net AUC | Raw pixel MLP AUC | Axial patch-pooling MLP AUC | Patch-pooling pooled AP | Patch-pooling AP lift |
|---|---:|---:|---:|---:|---:|
| PHerc. 1667 | 0.520200 | 0.553146 | 0.555255 | 0.275684 | 0.030333 |
| Paris 4 | 0.569639 | 0.556299 | 0.569278 | 0.302355 | 0.057642 |

The primary paired patch-pooling gain against the raw pixel MLP was +0.007544 across both folds and seeds, with mean pooled AP change +0.005557 and AP-lift change +0.003270. One paired AUC difference was negative, and the mean gain fell below the prespecified +0.01 criterion. The separate raw MLP versus U-Net comparison also fell short of its transfer criterion. These results identify a low-capacity profile architecture for further research, with incomplete evidence for consistent transfer.

A separate matched comparison evaluated a profile MLP whose hidden features were modulated by CT-only depth statistics from the entire tile, using 3,456 training tiles per model and two seeds in each fold. The capacity-matched control derived modulation from the pixel profile itself. The paired AUC gain was +0.008675 on the PHerc. 1667 holdout and −0.007164 on the Paris 4 holdout, for a mean effect of +0.000755. The result was insufficient for promotion and corroborates the importance of bidirectional transfer evaluation when introducing scan-dependent conditioning.

Fixed CT-guided diffusion of the raw pixel logits also yielded a negligible held-out AUC effect (+0.000839 versus unmodified logits), with essentially no gain from CT-profile similarity weights over uniform neighbor weights (−0.000010). A separate capacity-matched objective regularized latent ink–background contrast means and covariances between the two training cohorts. Across three seeds and 3,456 tiles per model, the paired mean check gain was +0.002954, below the fixed +0.01 criterion, while the mean search AUC was 0.497042. Together, these tests show that weak transfer is not resolved by the tested fixed diffusion or latent-alignment mechanisms.

### Fresh-initialization cross-scroll development evaluation

To examine transfer across distinct scrolls, models were initialized from scratch and trained on one cohort while excluding the other. Each held-out cohort contained a fixed, uniformly sampled set of 256 tiles selected without using the labels. Two seeds and 3,456 training examples per seed were used for each model and fold. The following reference results are evaluated separately by fold.

| Training cohort | Held-out cohort | Mixed tiles | Mean within-tile AUC | Seed SD | Pooled AP | Tile-constant AP | AP lift |
|---|---|---:|---:|---:|---:|---:|---:|
| Paris 4 | PHerc. 1667 | 81 | 0.541143 | 0.026863 | 0.264969 | 0.269492 | 0.029956 |
| PHerc. 1667 | Paris 4 | 63 | 0.525661 | 0.003412 | 0.249140 | 0.247981 | 0.029474 |

![Fresh reference cross-scroll evaluation](assets/scroll_holdout_reference.svg)

A matched architectural comparison tested a small learned, depth-shared axial convolution against a duplicate-input control. The mean paired AUC differences were +0.017401 on the Paris 4 holdout and −0.012199 on the PHerc. 1667 holdout. The contrast equally weighted across the four fold/seed pairs was +0.002601. Consequently, the architecture did not meet the predeclared promotion criterion of a +0.01 mean gain with positive gains in every pair. Spatial-block intervals were sensitive to the fold and included zero. These results demonstrate the importance of testing transfer in both directions. The sampled cohorts were used in earlier research, and this cross-scroll development exercise does not constitute a final independent assessment or establish whole-scroll performance.

### Analytical depth-profile transfer diagnostic

A regularized linear Fisher filter estimated from paired within-tile ink and background profiles provides a low-capacity comparison for the neural approaches. The filter was fitted using 256 mixed-class training tiles and 16,384 matched positive–negative pairs per seed and training cohort. All representations used matched data and 130 coefficients. The same fixed held-out tile subsets were scored with the same localization metrics, using two seeds. This analytical fit has a different training budget from the neural comparisons.

| Training cohort | Held-out cohort | Raw-profile AUC (mean) | Seed SD | Pooled AP | Tile-constant AP | AP lift |
|---|---|---:|---:|---:|---:|---:|
| Paris 4 | PHerc. 1667 | 0.564607 | 0.015116 | 0.271822 | 0.268408 | 0.044086 |
| PHerc. 1667 | Paris 4 | 0.533503 | 0.057820 | 0.276546 | 0.284651 | 0.037517 |

The prespecified locally standardized spectral-magnitude representation reduced the paired mean held-out AUC by 0.040955 relative to the raw-profile filter. Adding local standardized coefficients to raw depths yielded a mean gain of only 0.000721. Neither approach met the predeclared promotion criterion. The widely varying raw-filter results also show sensitivity to the training tile sample. These findings support retaining raw CT information as a control when investigating more complex profile representations.

### Surface-registered volumetric vision

A four-arm study compared the reference U-Net with a compact all-depth 2D encoder, a 3D encoder and an identically parameterized dual-coordinate 3D encoder. The volumetric encoders process spatial and depth neighborhoods jointly. The dual-coordinate counterpart estimates a bounded local axial landmark from CT-gradient energy and supplies both the raw and locally depth-registered volumes to shared 3D kernels. All compact models use the same multiscale 2D segmentation decoder. The registration receives neither labels nor masks. Its physical interpretation and external novelty have not been independently established.

The study used two fresh seeds, 864 training tiles per model in each single-training-cohort fold and the same fixed held-out subsets. All architectures used a matched full-mask objective comprising binary cross-entropy, soft Dice and a within-tile balanced logistic term. Results below report the two transfer directions separately.

| Model | Parameters | PHerc. 1667 holdout AUC | Paris 4 holdout AUC |
|---|---:|---:|---:|
| Reference U-Net | 275,737 | 0.555603 | 0.556979 |
| Compact 2D encoder | 55,217 | 0.530671 | 0.551812 |
| Raw 3D encoder | 57,553 | 0.549095 | 0.563471 |
| Surface-registered 3D encoder | 57,553 | 0.572604 | 0.554618 |

The primary surface-registration contrast yielded +0.023509 AUC on PHerc. 1667 but −0.008853 on Paris 4, for a paired mean gain of +0.007328 across folds and seeds. Mean within-fold pooled AP and AP-lift changes were +0.001799 and +0.009604. The predeclared transfer criterion was unmet. The raw 3D encoder improved the compact 2D encoder in all four fold/seed comparisons (mean +0.015042), but its average AUC was essentially tied with the original reference U-Net (mean difference −0.000008). Its substantially lower parameter count merits further study. Neither volumetric candidate qualifies for release promotion under the prespecified rules, and the evaluation remains exploratory.

A volumetric patch architecture also compared independent tokenwise MLP mixing with axial attention and axial-plus-spatial self-attention. Two learned depth queries decomposed patch representations into their common and differential components, and a common convolutional skip decoder preserved pixel resolution. The three patch models had approximately 98,100 parameters and identical raw-depth input; fresh fits used 864 training tiles, two seeds and both held-out directions. Full self-attention achieved a paired mean AUC gain of +0.001683 against the matched tokenwise MLP, with inconsistent seed effects, and −0.004877 against the original reference U-Net. Axial-only attention yielded −0.003862 versus the matched MLP. Neither tested attention configuration met the promotion criterion.

The larger-budget volumetric comparison used both training cohorts and evaluated the two fixed regions of PHerc. 139. Each model used 3,456 training tiles per seed and two fresh seeds, with a matched full-mask objective. A fourth, confidence-gated registration variant retained both raw and registered volumes but attenuated the estimated displacement according to the concentration of local axial-gradient energy. It had the same 57,553 parameters as the raw and fully registered 3D encoders. Confidence is a deterministic CT-only statistic of gradient concentration; physical boundary accuracy has yet to be verified.

| Model | Check AUC (mean) | Search AUC (mean) | Check pooled AP | Check AP lift |
|---|---:|---:|---:|---:|
| Reference U-Net | 0.530455 | 0.496576 | 0.527674 | 0.055669 |
| Raw 3D encoder | 0.531356 | 0.522334 | 0.526943 | 0.053953 |
| Surface-registered 3D encoder | 0.531973 | 0.503662 | 0.531596 | 0.054389 |
| Confidence-gated 3D encoder | 0.528982 | 0.518622 | 0.534984 | 0.057147 |

The confidence-gated variant's paired mean check AUC changes were −0.002375 against the raw 3D encoder and −0.002991 against the fully registered encoder. Both contrasts failed the fixed criterion despite small gains in pooled AP and AP lift. This study establishes that the directional gain observed in the smaller held-out volumetric comparison did not translate into a consistent improvement with the tested larger dual-cohort training design. The results are reported separately because the training and evaluation protocols differ.

## Scientific decision

The reference encoder–decoder remains the release candidate. The strongest observed profile and volumetric scores were obtained on reused development regions or previously used held-out cohort subsets, and their advantages were inconsistent across scrolls, seeds or secondary metrics. Consequently, the current evidence supports software reproducibility and a bounded set of comparative development findings, with independent localization performance and the reliability of the CT-derived surface landmark still open scientific questions.

### Compact CPU detectors

A controlled efficiency study trained compact 71,773-parameter encoder–decoders from two seeds with 3,456 samples per fit, comparing masked supervision with identical-budget distillation from the frozen 275,737-parameter RAW48 reference. Evaluation used both fixed PHerc. 139 development regions. The frozen teacher has a different training history and serves as reference context.

| Model | Check mean AUC | Search mean AUC | Check pooled AP | Teacher-relative CPU throughput |
|---|---:|---:|---:|---:|
| Frozen reference | 0.536632 | 0.536089 | 0.618549 | 1.00× |
| Compact supervised | 0.523775 | 0.528862 | 0.516146 | 1.40× |
| Compact distilled | 0.546672 | 0.539050 | 0.566431 | 1.40–1.44× |

Distillation improved mean check AUC relative to matched supervised students by 0.022897 and to the teacher by 0.010040. The paired 4×4 spatial-block intervals include zero for both check contrasts (7 blocks). Both distilled seeds had lower check pooled AP than the teacher, one had lower search AUC beyond the predeclared tolerance, and neither met the required 1.5× throughput improvement. The speed comparison used the same 64 timing tiles and three warmed passes at eight threads in a separate session from the streaming benchmark. The eligibility criteria were unmet and the compact detector is not selected for release. These are exploratory development findings with limited spatial and seed replication.

## Software verification

The CPU segment engine is evaluated separately from scientific model selection. [CPU inference benchmarks](benchmarks/CPU_INFERENCE.md) report matched throughput, numerical probability parity, real-mosaic Zarr cache measurements and synthetic memory scaling using the frozen reference checkpoint. The engine retains the existing model's localization performance and supports larger surface inputs with streamed output.

The reference implementation passed the following functional checks on the tested CPU environment.

| Check | Result |
|---|---|
| Depth selection, label/mask separation, tied predictions and masked loss | 3 regression tests passed |
| Synthetic preparation, training, inference and evaluation workflow | Passed |
| Checkpoint continuation compared with uninterrupted two-step synthetic training | Model and optimizer states equal bitwise |
| Reference model implementation parity with compatible weights on a permissible CT tile | Logits equal bitwise |

These are software verification results. The synthetic demonstration carries no scientific performance interpretation, and implementation parity does not measure discrimination or cross-scroll generalization.

See [Methodology](METHODOLOGY.md) for metric definitions and [Reproducibility](REPRODUCIBILITY.md) for running the software checks.
