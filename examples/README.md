# Synthetic software demonstration

These commands use generated random CT-like arrays and geometric binary annotations. They verify the data path and command-line operations. Evaluation on the synthetic training fixtures demonstrates functionality only.

Start from the repository root with the package installed or `src` on `PYTHONPATH`.

```bash
python -B examples/make_demo.py demo_data
python -B -m ashreader pack --volume demo_data/volume.npy --labels demo_data/labels.npy --mask demo_data/mask.npy --output demo_data/packed.npy
python -B -m ashreader train --manifest demo_data/manifest.json --config examples/demo_config.json --output demo_data/fit
python -B -m ashreader predict --volume demo_data/volume.npy --checkpoint demo_data/fit/checkpoint_000000002_complete.pt --output demo_data/probabilities.npy
python -B -m ashreader evaluate --manifest demo_data/manifest.json --checkpoint demo_data/fit/checkpoint_000000002_complete.pt --output demo_data/metrics.json
```

Choose a new demonstration directory for a fresh run. The two-step recipe creates small checkpoints and is not intended to learn a useful ink detector. All data are synthetic.
