# GPTFF2-Metal models trained on OMat24

GPTFF2-Metal was trained on 24,302,241 OMat24 configurations covering 60 metal
elements. The training set includes elemental metals and alloys with up to five
elements. Ternary and quaternary configurations make up 94% of the training set.

Both models have 1,218,460 parameters. The [Energy configuration](energy.json)
uses equal energy and force loss weights. The [Force configuration](force.json)
weights the force loss ten times as heavily as the energy loss. The checkpoints
were selected by validation energy MAE and force MAE, respectively.

Both checkpoints were evaluated on the same 1,895,458 internal test configurations.
The dataset was split by configuration, so a material or trajectory can appear in
multiple splits. The table reports test MAE across all 60 elements. Stress MAE
uses the six independent Voigt components.

| Checkpoint | Energy (meV/atom) | Force (meV/Å) | Stress (GPa) |
| --- | ---: | ---: | ---: |
| [GPTFF2-Metal-Energy](GPTFF2-Metal-Energy.pt) | 15.90 | 69.46 | 1.206 |
| [GPTFF2-Metal-Force](GPTFF2-Metal-Force.pt) | 26.60 | 61.47 | 1.445 |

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
