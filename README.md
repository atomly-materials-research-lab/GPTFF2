GPTFF2 is an upgraded version of the [Graph-based Pretrained Transformer Force Field
(GPTFF)](https://github.com/atomly-materials-research-lab/gptff) for inorganic materials. Compared with the original GPTFF, GPTFF2 introduces three architectural improvements:
- **Energy readout.** GPTFF2 sums per-atom energies, so total energy scales with the number of unit cells in a supercell.
- **Geometry encoding.** Legendre polynomials encode bond angles in three-body interactions. A smooth radial cutoff makes neighbor contributions vanish continuously at the cutoff.
- **Local attention.** Optional multi-head attention weights each atom's neighbors within the cutoff. The local radial density modulates the resulting atom update.

## Installation

With Python 3.12 or newer, run the following command from the repository root to install GPTFF2 in editable mode.

```bash
pip install -e .
```

## Quick Start

The default model is `GPTFF2-MatPES_PBE_2025.2`. For metals and alloys, the package
also includes `GPTFF2-Metal-Energy` and `GPTFF2-Metal-Force`. Select a checkpoint
with `model_name` in Python or `--model-name` on the command line. See the
[GPTFF2-Metal training coverage and test errors](pretrained/OMAT24-Metal/README.md).

```bash
gptff2 relaxation POSCAR --model-name GPTFF2-Metal-Force --output relaxed.cif
```

### Relax a structure

Python API:

```python
from pymatgen.core import Structure

from gptff2.tasks.relaxation import ASERelaxationRunner

structure = Structure.from_file("POSCAR")
runner = ASERelaxationRunner()
result = runner.run(structure)

relaxed_structure = result.final_structure
relaxed_structure.to(filename="relaxed.cif")
```

Command line:

```bash
gptff2 relaxation POSCAR --output relaxed.cif
```

Common options:

```bash
gptff2 relaxation POSCAR \
  --output relaxed.vasp \
  --device cpu \
  --model-path /path/to/checkpoint.pt \
  --no-relax-cell
```

The relaxation command currently uses the ASE backend. Output formats are
handled by pymatgen and are inferred from the output file suffix.

## Training

Create an `AtomicDataset` from labeled pymatgen structures:

```python
import numpy as np
from pymatgen.core import Structure

from gptff2.data import AtomicDataset, AtomicSample

structure = Structure.from_file("POSCAR")
dataset = AtomicDataset(
    samples=(
        AtomicSample(
            structure=structure,
            energy=-12.34,  # eV
            forces=np.zeros((structure.num_sites, 3)),  # eV/angstrom
            stress=np.zeros((3, 3)),  # raw VASP stress in kBar
            sample_id="material-1-frame-0",
            material_id="material-1",
        ),
    ),
    name="my-dataset",
)
dataset.to_file("dataset.json.gz")
```

Point the training config to the serialized dataset:

```yaml
data:
  dataset_path: dataset.json.gz
  dataset_format: atomic_json
```

Then launch training:

```bash
gptff2 train config.yaml
```

Resume an interrupted run from its latest complete epoch with:

```bash
gptff2 train config.yaml --resume output/last.pt
```

Resume requires the original trajectory-defining configuration and distributed
world size. Runtime settings such as device, worker count, graph cache, logging,
and output path settings may differ, although the resume checkpoint itself must
remain in `training.output_dir` so the associated best checkpoints are available.

For multi-GPU training, launch with PyTorch DDP:

```bash
torchrun --nproc_per_node=4 -m gptff2.cli train config.yaml
```

### Label conventions

- `energy`: total structure energy in eV.
- `forces`: array with shape `(num_atoms, 3)` in eV/angstrom.
- `stress`: raw VASP stress matrix or Voigt vector in kBar.

Energy and force labels are always required. Stress labels are required only
when `stress_loss_weight > 0`; set `stress_loss_weight: 0` for energy-force
datasets without stress.

### Config overview

`config.yaml` is organized into these sections:

- `model`: graph cutoffs, basis sizes, interaction blocks, readout settings,
  and attention settings.
- `element_references`: elemental reference energy source. Use `fit`, `null`,
  a mapping with atomic-number keys, or a YAML/JSON file path.
- `optimizer`: optimizer name, learning rate, weight decay, scheduler, and
  scheduler parameters.
- `training`: epochs, batch size, device, workers, AMP, output directory, seed,
  and distributed mode.
- `loss`: energy, force, and stress loss weights.
- `data`: dataset path, dataset format, split fractions, split seed,
  material-grouped splitting, and graph caching.

Scheduler timing uses at most `optimizer.scheduler_params.steps_per_epoch`
successful optimizer updates per epoch (default: 10), automatically capped by
the number of training batches. Batches skipped for non-finite losses do not
advance the schedule. `warmup_epochs` and `lr_cycle_epochs` use epoch units, while
`warmup_steps`, `T_max`, and the legacy `num_train_steps` use scheduler-update
units. A non-restarting cosine schedule stays at its minimum learning rate after
the configured decay interval.

Set `training.grad_clip_norm` to `0` to disable gradient clipping, or to a
positive finite value to clip the total gradient norm.

For large datasets, GPTFF2 also supports precomputed sharded HDF5 graph datasets:

```yaml
data:
  dataset_path: /path/to/dataset.gptff2
  dataset_format: sharded_hdf5_graph
```

Checkpoints are written atomically to the configured output directory. `last.pt`
contains the model, optimizer, scheduler, AMP scaler, random generators, and best
metrics required for epoch-level resume. `bestE.pt` and `bestF.pt` are lightweight
inference checkpoints for the best validation energy MAE and force MAE.

## Reference

If you found GPTFF2 useful, please cite our original GPTFF article:

```bibtex
@article{XIE2024,
title = {GPTFF: A high-accuracy out-of-the-box universal AI force field for arbitrary inorganic materials},
journal = {Science Bulletin},
year = {2024},
issn = {2095-9273},
doi = {https://doi.org/10.1016/j.scib.2024.08.039},
url = {https://www.sciencedirect.com/science/article/pii/S2095927324006327},
author = {Fankai Xie and Tenglong Lu and Sheng Meng and Miao Liu},
keywords = {Data Science, Molecular Dynamics, Graph Neural Network, Universal Fore Field},
}
```

GPTFF-mol uses the original GPTFF architecture. Its molecular models were trained on
the OpenGEM26 dataset of organic molecule optimization trajectories. The
[molecular checkpoints are available in the original GPTFF repository](https://github.com/atomly-materials-research-lab/GPTFF/tree/main/pretrained/molecular).

```bibtex
@misc{huang2026gptffmol,
title = {Graph Neural Network Force Fields (GPTFF-mol) for Organic Molecules from Optimization Trajectories (OpenGEM26)},
author = {Yifan Huang and Fankai Xie and Jiangnan Zheng and Tenglong Lu and Sheng Meng and Miao Liu},
year = {2026},
eprint = {2607.21369},
archivePrefix = {arXiv},
primaryClass = {physics.chem-ph},
doi = {10.48550/arXiv.2607.21369},
url = {https://arxiv.org/abs/2607.21369},
}
```
