# GPTFF-metal: A compact machine learning interatomic potential for metals and alloys

GPTFF-metal is a machine learning interatomic potential specifically developed
for metals and alloys within the GPTFF2 framework. It combines large-scale
training on metallic configurations with a compact neural network architecture
containing 1,218,460 trainable parameters.

The training pool contains 24,302,241 configurations selected from the Open
Materials 2024 (OMat24) dataset, including elemental metals and binary to
quinary alloys. Ternary and quaternary alloys account for the majority of the
configurations.

Two pretrained models are provided with different energy-to-force loss-weight
ratios. Both models predict energies, atomic forces, and stresses. The
checkpoints were selected based on the lowest energy and force mean absolute
errors (MAEs), respectively, on the internal validation set.

## Internal test set

The dataset was randomly partitioned by configuration into a training pool,
an internal validation set, and an internal test set using a random seed of 42.
The internal test set contains 1,895,458 configurations. Configurations from
the same material or trajectory may occur in different splits.

| Checkpoint | Energy MAE (meV/atom) | Force MAE (meV/Å) | Stress MAE (GPa) |
| --- | ---: | ---: | ---: |
| [GPTFF2-Metal-Energy](GPTFF2-Metal-Energy.pt) | 15.90 | 69.46 | 1.206 |
| [GPTFF2-Metal-Force](GPTFF2-Metal-Force.pt) | 26.60 | 61.47 | 1.445 |

## OMat24 validation subset

Both models were evaluated on a metallic subset of the official OMat24
validation set spanning 56 metallic elements. Following structural overlap
screening, 395,870 configurations were retained for evaluation. The energy and
force MAEs reported below correspond to Fig. 1 of the paper.

| Checkpoint | Energy MAE (meV/atom) | Force MAE (meV/Å) | Stress MAE (GPa) |
| --- | ---: | ---: | ---: |
| [GPTFF2-Metal-Energy](GPTFF2-Metal-Energy.pt) | 19.0 | 88.7 | 0.818 |
| [GPTFF2-Metal-Force](GPTFF2-Metal-Force.pt) | 27.6 | 78.9 | 0.837 |

Energy MAEs are calculated using per-atom energies with equal weight assigned
to each configuration. Force MAEs are calculated over all Cartesian force
components, and stress MAEs are calculated over the six independent components
of the symmetric stress tensor.

## Usage

To relax a metal structure from a POSCAR file and save the result as a CIF, run

```bash
gptff2 relaxation POSCAR --model-name GPTFF2-Metal-Force --output relaxed.cif
```

For a single-point calculation in Python, attach the ASE calculator to a structure.
Both checkpoints support energy, forces, and stress.

```python
from ase.build import bulk
from gptff2.interfaces import ASECalculator

atoms = bulk("Cu", "fcc", a=3.62)
atoms.calc = ASECalculator(model_name="GPTFF2-Metal-Energy")
energy = atoms.get_potential_energy()  # eV
forces = atoms.get_forces()            # eV/Å
stress = atoms.get_stress()            # eV/Å³, ASE Voigt order
```
