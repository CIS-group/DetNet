# DetNet

This repository implements **DetNet: A Chemically Intuitive, Determinant-Based Graph Neural Network for Chirality-Aware Molecular Representation Learning** by Jihoo Kim and Insung S. Choi.

DetNet learns a local neighbor order and uses signed determinants to encode molecular chirality. It uses a [MolNet_Equi](https://github.com/CIS-group/MolNet_Equi)-inspired scalar-vector backbone. The implementation covers R/S classification, stereoisomeric relationship classification, and enantiomeric ligand ranking.

## Requirements

The code was checked with Python 3.10, PyTorch 2.4.1, PyTorch Geometric 2.7.0, NumPy 2.2.6, and scikit-learn 1.7.2. Follow the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/#v241) for your CPU or CUDA environment.

## Data

Pass a directory of prepared PyTorch Geometric data with `--data-dir`. Use `train`, `validation`, and, when `--test` is supplied, `test` in place of `<split>`.

| Task | Files |
| --- | --- |
| R/S classification | `rs_<split>.pt` |
| Stereoisomeric relationship classification | `stereo2_<split>.pt` or `stereo3_<split>.pt` |
| Enantiomeric ligand ranking | `ranking_<split>.pt` and `ranking_<split>_full_pairs.pkl` |

The `train.py` help text describes the expected graph fields, pair indices, and fixed-ordering inputs.

## Models

| File | Purpose |
| --- | --- |
| `detnet.py` | Scalar-vector backbone, DetConv, chirality message passing, and molecular readout |
| `initialization.py` | Seeded initialization used for the paper experiments |
| `train.py` | Training, validation checkpoint selection, and optional test evaluation |

## Training

DetNet uses one DetConv head (C1) for classification and four heads (C4) for ligand ranking.

```sh
python train.py --task rs --data-dir data --output-dir runs/rs42 --seed 42 --test
python train.py --task stereo2 --data-dir data --output-dir runs/stereo2_42 --seed 42 --test
python train.py --task ranking --data-dir data --output-dir runs/ranking42 --seed 42 --test
```

Use `--task stereo3` for the three-stereocenter dataset. Classification selects the checkpoint with the lowest validation binary cross-entropy. Ligand ranking selects by validation ranking accuracy, using validation mean squared error to break ties.

Run `python train.py --help` for ordering, ablation, and device options.
