# Examples

Copy a folder into your project before you use or change it, for example `cp -r reference/examples/transmon-control .` in a project from `entanglix setup-project`. The commands on the example pages assume such a copy.

**Studies with results:**

| Folder | Shows | Runs in an installation |
|---|---|---|
| [readout](readout/README.md) | A transmon with a readout resonator: dispersive shift, coherence during readout, Purcell decay, and a threshold study | All but the threshold study |
| [transmon-control](transmon-control/README.md) | An X gate with two solvers, and a solver plugin of your own | Yes |
| [transmon-calibration](transmon-calibration/README.md) | Fitting a flux-tunable transmon to spectroscopy, up to the update of the system file | Yes. The script that does all steps needs a checkout |
| [transmon-codesign](transmon-codesign/README.md) | Choosing a shunt capacitance by the gates it allows | The single steps. The script needs a checkout |
| [catalog](catalog/README.md) | Using a promoted device and pulse again | The single steps. The script needs a checkout |

**Models to start from,** each a `system.toml`:

| Folder | Model |
|---|---|
| `lc-circuit` | An inductor and a capacitor |
| `junction-shunt` | A junction with a shunt capacitor |
| `fluxonium` | A junction with an inductor, at an external flux |
| `two-mode-circuit` | A circuit with two coordinates, solved in declared groups |
| `qubit-resonator`, `three-subsystem` | Coupled subsystems |
| `two-level`, `lossy-oscillator` | Your own matrices, with losses |

The scripts beside this page run reference calculations in a source checkout.
