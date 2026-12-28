# Dispersive readout of a transmon

**Questions:** how strongly does a readout resonator see the qubit, how much does a weak readout drive disturb it, and how fast does the qubit decay through the resonator?

**Model:** [system.toml](system.toml) is a transmon with `EC = 0.25 GHz` and `EJ` of 12, 13.5 or 15 GHz, coupled to a 7 GHz resonator that loses photons at 0.03 per ns. The qubit keeps 5 levels and the resonator 6. The 0-1 coupling is 0.081 to 0.086 GHz.

| File | Computes |
|---|---|
| [dispersive.toml](dispersive.toml) | The dispersive shift χ for each `EJ` |
| [dephasing.toml](dephasing.toml) | The qubit's coherence after 100 ns of readout, for each `EJ` and three drive amplitudes. It uses [readout.toml](readout.toml), the quantity in [quantities.py](quantities.py), and the GPU |
| [purcell.toml](purcell.toml), [purcell-cuda.toml](purcell-cuda.toml) | Decay of the excited qubit over 1,600 ns, in the lab frame on a CPU, and in a rotating frame on a GPU |
| [floquet.py](floquet.py) | The qubit's shift under a periodic drive, from quasienergies |
| [investigate.py](investigate.py) | The [threshold study](#threshold-study) |

## Results

**Dispersive shift.** χ, half the change of the resonator's frequency between the qubit's two states, goes from −0.435 MHz at `EJ = 12 GHz` to −0.734 MHz at 15 GHz.

**Coherence during readout.** The qubit starts in an equal superposition and the resonator empty. The table gives the coherence C = 2|ρ₀₁| after 100 ns, which is 1 at the start. Even without a drive, some is lost.

| `EJ` | No drive | 0.001 GHz | 0.002 GHz |
|---|---:|---:|---:|
| 12 GHz | 0.997271 | 0.996449 | 0.993327 |
| 13.5 GHz | 0.995635 | 0.991608 | 0.983839 |
| 15 GHz | 0.993890 | 0.988401 | 0.976614 |

The loss grows with the drive and with |χ|, as expected. Twice the amplitude causes 3 to 5 times the additional loss.

**Purcell decay.** At `EJ = 15 GHz`, the excited population is 0.888 after 1,600 ns in the lab frame, and 0.892 in the rotating frame. The simple estimate κ(g/Δ)² gives 0.896.

**Shift under a periodic drive.** At `EJ = 13.5 GHz`, a 6.9 GHz drive on the resonator, without losses, shifts the qubit by −0.74, −2.94 and −11.78 kHz at amplitudes of 0.005, 0.01 and 0.02 GHz: four times the shift for twice the amplitude.

## How accurate are these numbers

- **Levels and integration.** More levels and tighter tolerances changed the tested readout and decay results by less than `1e-6`. A second program, dynamiqs, agreed within the same limit at the points that were compared.
- **Rotating frame.** The coherence grid uses the rotating-wave approximation. Against the lab frame, the coherence after 100 ns was wrong by up to `4e-4` at the points compared. So the first step at `EJ = 12 GHz`, a loss of `8e-4`, is not resolved.
- **Signs of the levels.** They are [arbitrary](../../docs/operations/protocols.md#an-initial-state-from-a-file). The coherences here, also in the threshold study, belong to a negative ⟨0|`q.charge`|1⟩ at each `EJ`, as on the x86 machine that computed them. On an Arm machine it was positive at 12 and 13.5 GHz. The qubit then starts in another superposition and loses less: at 13.5 GHz, the coherence is 0.995949 at a drive of 0.001 GHz, and 0.992639 at 0.002 GHz.
- **Checks.** The requested checks passed. They test short pieces of the evolution within its own frame, and they do not test the rotating-wave approximation.

**What this does not show.** The drive is weak, with at most 0.12 photons in the resonator. A real measurement uses many more. The coherence also contains relaxation, so it is not a pure dephasing rate.

## Run

```sh
entanglix sweep readout/dispersive.toml
entanglix check <run> spectral_refinement

entanglix sweep readout/dephasing.toml          # for a CPU, set device = "cpu" in readout.toml
entanglix check <run> integrity segments diagnostics

entanglix simulate readout/purcell.toml
entanglix run-script readout/floquet.py --system readout/system.toml
```

In the sweep, the drive and frame frequencies change with `EJ`, as linked values. If you change the list of `EJ`, change them too: they are the midpoints between the resonator's two dressed frequencies.

`floquet.py` finds the qubit's states by their overlap with the undriven ones, and stops if a match is not clear. It publishes its own numerical evidence, since Entanglix has no checks for your own scripts.

## Threshold study

**Question:** at which drive amplitude A does the additional loss C(0) − C(A) reach 0.01 after 100 ns?

The search starts from the grid above and halves the interval that contains the threshold, in the fast rotating frame. Then it tests both ends of the interval in the lab frame, once with the same levels and once refined, with more levels and tighter tolerances. An interval is confirmed if the refined loss is below 0.01 at its lower end and above 0.01 at its upper end, each by more than the refinement changed it.

| `EJ` | Interval | Width | Lab frame |
|---|---|---|---|
| 13.5 GHz | 0.001750 to 0.001875 GHz | `1.25e-4` | Confirmed |
| 13.5 GHz | 0.001796875 to 0.0018125 GHz | `1.56e-5` | **Not confirmed** |
| 15 GHz | 0.001375 to 0.0015 GHz | `1.25e-4` | Confirmed |
| 15 GHz | 0.0014375 to 0.001453125 GHz | `1.56e-5` | Confirmed |

At `EJ = 12 GHz`, the loss stays below 0.004 in the range, so there is no threshold.

**The lesson.** Narrowing the interval eightfold gave a more precise answer that was wrong at `EJ = 13.5 GHz`: in the lab frame, the loss at the lower end was already `3.6e-6` above 0.01. All requested checks had passed, because they do not compare the two frames. More steps in the rotating frame could not have helped. The next step is a search in the lab frame, at about six times the cost per point. The rotating frame can still supply the interval to start from.

**Limits.** The search assumes that coherence falls steadily with the amplitude, and tests that only at the computed points. The difference of `3.6e-6` is small, but 19 times the change by the refinement.

The full study computed all four intervals, in 52 jobs and about five minutes of computing. Scripts made all the choices, not an agent.

**Run it in a source checkout.** The script [investigate.py](investigate.py) does this study as an [investigation](../../docs/operations/investigations.md), with fewer intervals. This gives the two wide ones:

```sh
uv run --locked --exact python examples/readout/investigate.py draft research_runs/threshold-client --runs-root research_runs/threshold --case normal --checkpoint 10 --job-count 60
uv run --locked --exact entanglix investigation-decision <investigation path> start --revision 1
uv run --locked --exact python examples/readout/investigate.py run research_runs/threshold-client
```

You start the investigation; the script never does. `draft` writes its path to `client.json` in the first folder. With `--case early-stop --job-count 100`, a new study asks for the narrow intervals as well. It stops at the failed confirmation at `EJ = 13.5 GHz`, so the last row of the table comes only from the full study. If the script is interrupted, repeat its `run` command: it continues from the recorded runs.
