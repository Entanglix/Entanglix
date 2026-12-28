# Introduction

This page is for physicists who want to know what it is like to work with Entanglix. It has no commands and no file formats. For those, see the [README](../README.md).

## The idea

You study superconducting circuits, and you have a question about a device. You put it to your AI agent in plain words. Then three parties share the work:

- **Your agent** writes the model and the calculation, reads the results and explains them.
- **Entanglix** runs the calculation with established programs, such as scqubits for circuits and QuTiP for dynamics, and records exactly what was computed.
- **You** choose the question, agree to what is run, and decide what the results are good for.

## An example: how strongly may a readout be driven?

Reading out a transmon through a resonator disturbs it. A stronger drive gives a clearer signal and costs more of the qubit's coherence. How strong may the drive be?

**The question has to be made precise first.** Here it became: at which drive amplitude does 100 ns of readout cost 0.01 more coherence than the same 100 ns without a drive? Coherence means C = 2|ρ₀₁|, which is 1 for an equal superposition, and the additional loss at amplitude A is C(0) − C(A) at the end of the 100 ns. The device was a transmon with a charging energy of 0.25 GHz and a Josephson energy of 12, 13.5 or 15 GHz, coupled to a 7 GHz resonator. The plan also stated what would count as an answer, before anything was computed.

**A coarse look.** Nine simulations, three amplitudes for each device, showed where the answer lies. At 12 GHz the loss never reached 0.01. At 13.5 and 15 GHz it did, somewhere between amplitudes of 0.001 and 0.002 GHz.

**Closing in.** Each further simulation halved the interval. These used the rotating-wave approximation, which leaves out the fast oscillating terms and takes about a second for each point.

**Testing the answer.** Both ends of each interval were then computed again without the approximation, and once more with extra energy levels and tighter tolerances. This takes 6 to 20 times as long. An interval counts as confirmed only if the loss is below 0.01 at its lower end and above 0.01 at its upper end, each by more than the extra levels and tolerances changed it:

| Josephson energy | Threshold between | Confirmed without the approximation |
|---|---|---|
| 13.5 GHz | 0.001750 and 0.001875 GHz | Yes |
| 15 GHz | 0.001375 and 0.001500 GHz | Yes |

**One step too far.** The search was then continued to intervals eight times narrower. At 15 GHz the new interval was confirmed. At 13.5 GHz it was not: without the approximation, the threshold lies just below the interval. The narrower answer was more precise, and wrong.

The numerical checks that had been requested all passed, and rightly so. They tested whether each simulation was solved correctly within its approximation. They did not test whether the approximation is good enough for a question this fine. Only the second calculation showed that.

So the study ended with a confirmed interval for each device: 0.000125 GHz wide at 13.5 GHz, and 0.000016 GHz wide at 15 GHz. Both assume that the loss grows steadily with the amplitude, which was tested only at the computed points. The next step is clear too. The approximation can still show where to look, but a finer interval has to be found without it.

In this study, scripts followed the plan. The one among the examples repeats it up to the failed confirmation, where its terms say to stop and ask you. With an agent, you discuss each step in a conversation instead. The records and your decisions are the same. The [readout example](../examples/readout/README.md) has all numbers and limits.

## What the example shows

**Every number can be traced.** Each calculation keeps its inputs, its code, the program versions and its result. You can repeat it months later, or ask where a value in a figure came from. Failed attempts are kept too.

**Checks answer the question they were asked.** None runs by itself. You or your agent request the ones that matter, and a passed check says only what it tested. Entanglix never stamps a result as correct.

**You keep the decisions.** Your agent starts the work that you agreed to. For a longer study you can approve written terms first: what may vary, how much may be spent, and when to stop and report. Changing your device file from a fit, and publishing a design for later use, are left to you.

**An unresolved question is a result.** "The data do not decide between these two devices, and this measurement would" is more useful than a ranking that rests on noise.

## What it cannot tell you

- **Whether the model describes your device.** A simulation answers for the circuit you wrote down. Entanglix can fit that circuit to measured spectroscopy and test the fit on data you held back, but you judge what is missing from it.
- **Whether your agent understood you.** Read what it says it will run, and which runs its conclusions name.

## What else you can ask for

- The spectrum of a circuit, and how it changes with flux or a design value.
- Dynamics with drives and losses, on a CPU or an NVIDIA GPU.
- A pulse for a gate, checked by an independent simulation.
- Device parameters from two-tone spectroscopy, with honest uncertainties.
- A comparison of devices by the gates they allow.

The [examples](../examples/README.md) contain one study of each kind, with its results and what it does not show. To begin, follow the [README](../README.md): install Entanglix, set up a project, and ask your first question.
