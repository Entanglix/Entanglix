# Modeling in the session

Modeling in the session runs on CPU, with the Python named in this project's Entanglix MCP entry: `PYTHON script.py`. Start from what the user has: a schematic, a netlist, component values, design targets or an existing model. To evolve a state, see "Evolve a state" in `reference/operations/python.md`. A derivative needs a script that runs as a job: see "Differentiate with respect to a drive" in `reference/operations/python.md`.

## Load the model a job would use

This uses `transmon.toml`, the first file in `reference/operations/system-spec.md`:

```python
import entanglix
from entanglix.models import load_system
from entanglix.quantities import solve_spectrum

system = load_system("transmon.toml", parameters={"EJ": 14.0})
spectrum = solve_spectrum(system, levels=4)
energies = spectrum.energies_ghz
print(entanglix.__version__, energies[1] - energies[0])
```

- `parameters` sets parameters the file declares, as a job's `[parameters]` does. To change the truncation or topology, edit a copy of the file.
- `system` has `hamiltonian_ghz` and the named dimensionless `operators`, all QuTiP operators in the retained basis, and `dimensions`, `subsystem_ids` and `provenance`, which includes a circuit's `converted_branches`. NumPy functions need the array, from `.full()`.
- `solve_spectrum` computes only the lowest `levels` states. `spectrum.vectors` holds them in columns, in the model's basis.
- `spectrum.bare_label(k)` is state k's product label, or `None` if it has none, and `spectrum.dressed_index((1, 0))` is the state with that label, or an error. Labels need a composite or a circuit with a hierarchy.
- For `LX` labels, pass `Labels(method="LX", order=[...])` from `entanglix.quantities` as the third argument, and the model's full dimension as `levels`. `SKILL.md` says when to use it.

## From capacitances and inductances to energies

A circuit netlist takes `capacitance` in fF and `inductance` in nH and converts them. A constructor takes energies:

- `charging_energy`: `E_C/h = e²/(2hC) = 19.370 GHz·fF / C`
- `inductive_energy`: `E_L/h = (Φ0/2π)²/(hL) = 163.46 GHz·nH / L`

A node joined to others has the loaded charging energy `E_C,i = (e²/2)(C⁻¹)ᵢᵢ`. In the capacitance matrix, `Cᵢᵢ` sums every capacitance at node `i`, junctions included, and `Cᵢⱼ` is minus the capacitance between nodes `i` and `j`. These are lumped elements; stray capacitance is for the author to add.

## Coupled modes: one circuit or a composite

Both give the product of the modes' eigenbases, with one subsystem per mode, so frames, populations and labels name each mode.

| | One circuit, one group per mode | Composite of single modes |
|---|---|---|
| Couplings | Follow from the netlist | You derive them |
| Subsystems | Named after coordinates, such as `theta1` | Named by you |
| Operators | Belong to nodes, such as `node1.charge`, and can act on several groups | Belong to one mode, such as `a.charge` |

In a composite, the capacitive coupling between two circuit or constructor subsystems is a product of their charges. Its coefficient comes from the same matrix as the loaded charging energies: `g/h = 4e²(C⁻¹)ᵢⱼ/h = 8 × 19.370 GHz·fF × (C⁻¹)ᵢⱼ`. Write it as `coefficient = { value = g, unit = "GHz" }` with `factors = ["a.charge", "b.charge"]`. Charges count Cooper pairs and are relative to the offset. For another coupling, convert the physical one to the normalization of the operators it uses. If the whole device fits in one netlist, compare the composite with that circuit.

## Explore with scqubits and sympy

- **The symbolic Hamiltonian of a circuit:** `load_circuit("transmon.toml").sym_hamiltonian_expr()`, from `entanglix.models`, gives a sympy expression in GHz with charges, phases, offsets `n_gK` and fluxes `ΦK`. `load_circuit` takes `parameters` like `load_system`.
- **A few states of a scqubits object:** `circuit.eigensys(evals_count=4)`, or `eigenvals` for energies only. The vectors are in that object's own basis, so do not apply them to the loaded model's matrices.
- **Derivations:** nothing ties a sympy expression to the model. Evaluate it at one point and compare with the loaded model.

## Check a number

Before reporting a small coupling, a transition frequency or a shift, compute it again from a copy of the file with larger cutoffs, `hierarchy_levels` or `retained_levels`, and report the change with the number. The built-in spectral refinement compares excitation energies only, so a coupling or a derived shift always needs this. Reading an expression does not.

Compare with a reference only when the user has one, such as a published value. To fit measured spectra, use the `calibrate` protocol.

## Signs

- **Offset charge:** Entanglix uses `n − ng`, for `offset_charges` and a transmon's `ng`. scqubits' `Circuit` uses `n + n_g`, so its `ngK` has the opposite sign.
- **Flux:** a fluxonium constructor follows scqubits' sign. The matching circuit depends on the direction of its closure branch. Energies alone cannot confirm a flux sign; compare a signed expectation, such as the phase.
- **Eigenvectors:** their phases are arbitrary. Between separately built models, compare energies, magnitudes of matrix elements or projectors, not signed matrix elements.
- **Capacitive coupling:** the coefficient of a charge product is positive.

## Record where a value came from

When a parameter comes from a session script, name the script in the system file:

```toml
[parameters.EJ]
value = 14.0
unit = "GHz"
source = "derivations/ej_from_target.py"
```

Every run that uses the file keeps the path, but not the script. To keep a script together with its outputs, run it with `run_script`.
