# Software status

**0.1.0rc1 — reference implementation candidate**

| Capability | Status |
|---|---|
| Fixed-window CT encoder–decoder | Implementation parity verified |
| Aligned NumPy tile validation and preparation | Tested |
| CPU training and checkpoint continuation | Tested on synthetic fixtures |
| Pixel-probability inference | Tested |
| CPU segment inference with overlap blending | Tested on synthetic arrays and two real training-cohort mosaics |
| Local Zarr v2 reads and TIFF/NPY output | Tested on raw and compressed fixtures, reconstructed real CT mosaics and CLI examples |
| CPU backend selection | Tested on 64 real CT tiles; localization parity verified on 316 development tiles |
| Configurable 4D/5D model adapter | Tested on synthetic models; external model artifacts pending |
| Masked localization metrics | Tested |
| Distribution package installation on a clean environment | Pending |
| Matched reference, depth coverage and feature comparisons | Completed on reused development regions; reference retained |
| Cross-scroll reference evaluation and raw-profile transfer | Exploratory benchmarks complete on two held-out cohort subsets; transfer remains inconsistent |
| Three-dimensional vision and CT-only surface registration | Matched development studies complete; directional gains require further investigation |
| Architecture and objective selection | Reference implementation retained after predeclared comparative evaluations |
| Independent cross-scroll evaluation | Pending |
| Additional community formats and hosted model interoperability | Pending verification |
| Public weights and data artifacts | Pending rights review |
| Software license | MIT (owner-approved) |
| Citation metadata | Pending final author review |

See [Results](RESULTS.md) for the scope of reported evidence and [Limitations](LIMITATIONS.md) for scientific context.
