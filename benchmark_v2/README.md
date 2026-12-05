# CryoUnroll v2.0: a controlled benchmark of physics-informed unrolling for cryo-electron tomography

This folder contains the code, configurations and job scripts behind every number, table and figure in:

> Elumalai E, Gupta KK. *Physics-informed algorithm unrolling for missing-wedge restoration in cryo-electron tomography: a controlled benchmark.* Submitted to *Proteins: Structure, Function, and Bioinformatics* (2026).

Version 1 of CryoUnroll (the original method code) remains in the rest of this repository. Version 2.0 adds an exact, adjoint-consistent projector, supervised and self-supervised training, the synthetic and experimental benchmarks, and the comparison with WBP, SIRT, TV, IsoNet and DeepDeWedge.

**The main findings, in brief.** Unrolling restores most of the missing wedge when it is trained with ground truth from the same simulator. Without ground truth it trails DeepDeWedge and IsoNet. On experimental data (CryoET Data Portal dataset 10440), no CryoUnroll variant beat total-variation reconstruction. We report these negative results in full.

## Contents

| Path | What it is |
| --- | --- |
| `cubench/geometry_np.py`, `geometry_torch.py` | Two-branch Joseph projector with an exact adjoint (NumPy reference and PyTorch GPU versions) |
| `cubench/model.py` | CryoUnroll network (`paper`: K = 3, 16 channels; `large`: K = 6, 32 channels, dilated) |
| `cubench/train.py` | Supervised training, and self-supervised training (cross-split measurement consistency plus equivariant imaging) |
| `cubench/classical.py` | WBP, SIRT and TV (Chambolle–Pock) on the same projector |
| `cubench/phantoms.py` | Crowded synthetic phantoms (vesicles with bilayers, complexes, filaments) and tilt-series simulation |
| `cubench/metrics.py` | PCC, SSIM, FSC, FSC area, wedge-restricted FSC, cone-FSC anisotropy, withheld-tilt FRC |
| `cubench/realdata.py`, `external.py` | MRC I/O, IMOD alignment, high-pass filtering, wrappers for IsoNet and DeepDeWedge |
| `scripts/run_synthetic.py` | Synthetic benchmark: generate, classical, train, CryoUnroll, external, metrics |
| `scripts/run_real.py` | Experimental benchmark: prepare, classical, train, CryoUnroll, withheld-tilt tests |
| `scripts/sim2real_test.py` | Applies the synthetic-trained models to the experimental tomogram |
| `scripts/download_real.py` | Downloads dataset 10440 from the CryoET Data Portal |
| `scripts/make_figures_tables.py` | All manuscript tables (Markdown, CSV, LaTeX) and `manuscript_values.json` |
| `scripts/make_paper_figures.py` | Figures 2–4 of the paper |
| `configs/` | Exact settings used for the paper (`synthetic.yaml`, `real.yaml`, `external.yaml`) |
| `slurm/` | Slurm job scripts used on the C-DAC BRAF cluster |
| `tests/` | 18 unit tests (adjointness, analytic projections, NumPy vs PyTorch agreement, masks) |

## Install

Tested on Linux with an NVIDIA Tesla V100-PCIE-32GB, CUDA 12.4, Python 3.11 and PyTorch 2.6.0.

```bash
conda create -n cubench -c conda-forge python=3.11 -y
conda activate cubench
pip install -r requirements.txt        # choose the PyTorch wheel for your CUDA version
python -m pytest tests -q              # all 18 tests should pass
```

The external tools run in their own environments, as in the paper:

* **DeepDeWedge**: environment `ddw` (PyTorch 2.2.0, CUDA 11.8), installed from its GitHub repository.
* **IsoNet 0.2**: environment `isonet` (TensorFlow 2.15).

Their command templates are in `configs/external.yaml`. Check them against your installed versions with `--dry-run` before a full run.

## Reproduce the paper

```bash
# 1. Synthetic benchmark (5 conditions, 10 held-out phantoms each)
python scripts/run_synthetic.py --config configs/synthetic.yaml \
       --steps generate classical train cryounroll metrics
python scripts/run_synthetic.py --config configs/synthetic.yaml --steps external_ds metrics

# 2. Experimental benchmark (CryoET Data Portal dataset 10440)
python scripts/download_real.py --dataset-id 10440 --n-runs 7 --out data/real/raw
python scripts/run_real.py --config configs/real.yaml \
       --steps prepare classical train cryounroll wedgetest summary
python scripts/sim2real_test.py

# 3. Tables and figures
python scripts/make_figures_tables.py     # -> results/manuscript/
python scripts/make_paper_figures.py      # -> results/paper_figures/
```

The job scripts in `slurm/` run the same steps on a Slurm cluster. On one V100, approximate times were:

* supervised training: 16 min (paper) and 53 min (large);
* self-supervised training: 40 min and 1 h 50 min;
* DeepDeWedge: 0.9 h;
* IsoNet: 12.4 h.

Seeds are fixed (training phantoms 1000–1039, validation 5000–5003, test 9000–9009), and the noise seeds are derived deterministically from the condition and phantom.

## Known failures (reported in the paper)

* At per-tilt SNR 0.1, supervised training collapses to an almost zero output.
* Synthetic-trained models applied to experimental data set 97.9% (paper) and 99.9% (large) of central voxels to exactly zero.
* Self-supervised training on experimental data without input high-pass filtering and a support constraint places density sheets at the box faces. These sheets can score well on withheld-tilt tests, so always inspect the reconstructions as well.

## Data

* **Experimental data:** CryoET Data Portal dataset 10440 (CZII CryoET Object Identification Challenge, experimental training data); Peck et al., *Nat Methods* 2025;22:1819–1823.
* **Synthetic data:** generated by the code from the seeds above. No phantom files need to be downloaded.

## Citation and licence

Please cite the paper above (the DOI will be added on publication) and this release: https://doi.org/10.5281/zenodo.24852264.
The licence is the same as the rest of this repository.

## Acknowledgement

The computational infrastructure and support provided by the Bioinformatics Resources & Applications Facility (BRAF), funded by the National Supercomputing Mission, Government of India, at the Centre for Development of Advanced Computing (C-DAC), Pune, are gratefully acknowledged.
