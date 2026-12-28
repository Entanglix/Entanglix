"""How to build operators for cuDensityMat and run a solve with them, on the GPU only.

It measures the adapter as it was at commit bb546ff, whose environment and code it needs. There,
run .venv-runner/bin/python tests/probes/cudensitymat_usage.py --output FILE, on an
otherwise idle GPU. It compares ways of using cuDensityMat with each other, never with a CPU
engine, and changes no installed package.

- operators: one action (right-hand side) for each way of building the same operator
- storage: a factor held as a matrix or by its diagonals, the main one and its neighbours
- relaxation: a subsystem's relaxation channels one by one, or as one ket-bra operator
- steps: the same Verner 7 steps run by QuTiP, which orders each addition and each action by
  itself; with one kernel for each stage's additions; or with a whole step recorded once as a
  CUDA graph and replayed with a single order
- expectations: from downloaded states, through e_ops, or from an operator that is reused with
  its workspace

An action is timed as released, where every call waits for the GPU, and recorded, which leaves
only the GPU's work. Recording needs drives that a GPU callback computes, not a CPU callback.

Every action and expectation value is checked against NumPy, applying the model's factors to
the same random state; every solve is checked against the one that runs as the adapter does.
Density matrices use the operator that the adapter itself builds. It refuses kets, so for them
the same products are built here, in one term. QuTiP's ket solver puts the drive in a term of its
own, which makes no measurable difference.
"""

import argparse
import json
import math
import os
import time
from functools import cache
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cupy as cp
import cupyx
import cuquantum.densitymat as cd
import numpy as np
import qutip as qt
import qutip_cuquantum as qcu
import scqubits as scq
from qutip.solver.integrator import IntegratorVern7
from qutip.solver.integrator.verner7efficient import vern7_coeff

from entanglix.engines.cudensitymat import CuQuantumIntegrator, local_storage
from entanglix.engines.frames import prepare_dynamics
from entanglix.evolution import (
    Carrier,
    EvolutionInput,
    RotatingFrame,
    expectations_from_states,
    normalize_input,
)
from entanglix.models import ConstructedSystem, TensorTerm, load_system

ROOT = Path(__file__).resolve().parents[2]
KET, BRA = False, True
RTOL, ATOL = 1e-7, 1e-9
# QuTiP's Verner 7: stage weights, the step's weights, stage times, and error weights.
B, C, E = (np.asarray(vern7_coeff[name]) for name in "bce")
STAGES = len(B)
A, C = np.asarray(vern7_coeff["a"])[:STAGES, :STAGES], C[:STAGES]


# Models


def fluxonium(levels, ej=5.0):
    circuit = scq.Fluxonium(EJ=ej, EC=1.2, EL=0.8, flux=0.48, cutoff=110, truncated_dim=levels)
    esys = circuit.eigensys(evals_count=levels)
    energies = esys[0] - esys[0][0]
    return energies, circuit.n_operator(energy_esys=esys), circuit.phi_operator(energy_esys=esys)


def ladder(levels):
    lower = np.diag(np.sqrt(np.arange(1, levels)), 1).astype(complex)
    return lower, lower + lower.T


def system_of(name, dimensions, hamiltonian, drive, dissipators=()):
    """A model from terms given as (coefficient, {mode: matrix})."""

    def term(coefficient, factors):
        return TensorTerm(coefficient, tuple(factors.get(m) for m in range(len(dimensions))))

    ids = tuple(map(str, range(len(dimensions))))
    basis = "isolated_eigenstates"
    return ConstructedSystem(
        name,
        tuple(dimensions),
        basis,
        {"subsystem_bases": dict.fromkeys(ids, basis)},
        tuple(term(*item) for item in hamiltonian),
        drive_terms={"drive": (term(*drive),)},
        dissipator_terms={
            str(k): ((term(1, factors),), rate) for k, (factors, rate) in enumerate(dissipators)
        },
        subsystem_ids=ids,
    )


def started(system, frequency, frame=None, populated=(0,), **options):
    ket = np.zeros(math.prod(system.dimensions), complex)
    ket[list(populated)] = len(populated) ** -0.5
    return system, EvolutionInput(
        ket,
        np.array([0.0, 1.0]),
        drive_amplitudes_ghz={"drive": 0.03},
        carriers={"drive": Carrier(frequency, 0.4)},
        frame=frame,
        rtol=RTOL,
        atol=ATOL,
        **options,
    )


def lab_readout(levels, photons, channels=None):
    """A driven, lossy resonator and a fluxonium that relaxes between every pair of levels, or
    over only so many channels."""
    energies, charge, _ = fluxonium(levels)
    lower, position = ladder(photons)
    relaxation = []
    for i in range(levels):
        for j in range(levels):
            if i != j:
                jump = np.zeros((levels, levels), complex)
                jump[i, j] = 1
                heating = math.exp(-max(0, energies[i] - energies[j]))
                relaxation.append(({0: jump}, 1e-3 * abs(charge[i, j]) ** 2 * heating + 1e-9))
    system = system_of(
        "lab readout",
        (levels, photons),
        [
            (1, {0: np.diag(energies)}),
            (6.5, {1: np.diag(np.arange(photons))}),
            (0.1, {0: charge, 1: position}),
        ],
        (1, {1: position}),
        [*relaxation[:channels], ({1: lower}, 0.02), ({1: lower.T}, 0.001)],
    )
    return started(system, 6.5)


def rotating_readout(photons):
    """The bundled readout example with more photons, in the rotating frame, from a transmon in
    a superposition."""
    example = load_system(ROOT / "examples/readout/system.toml")
    transmon, _, coupling = example.hamiltonian_terms
    lower, position = ladder(photons)
    system = system_of(
        "rotating readout",
        (example.dimensions[0], photons),
        [
            (transmon.coefficient_ghz, {0: transmon.factors[0]}),
            (7.0, {1: np.diag(np.arange(photons))}),
            (coupling.coefficient_ghz, {0: coupling.factors[0], 1: position}),
        ],
        (1, {1: position}),
        [({1: lower}, 0.03)],
    )
    return started(system, 7.0, RotatingFrame({"0": 7.0, "1": 7.0}, rwa=True), (0, photons))


def chain(qubits, levels):
    """Kets of a fluxonium chain with an oscillator between neighbours, driven in the middle."""
    parts = [fluxonium(levels, 4.0 + 0.4 * (site % 5)) for site in range(qubits)]
    _, position = ladder(levels)
    hamiltonian = [(1, {site: np.diag(part[0])}) for site, part in enumerate(parts)]
    for left in range(qubits - 1):
        mode = qubits + left
        hamiltonian += [
            (9.0 + 0.3 * left, {mode: np.diag(np.arange(levels))}),
            (0.15, {left: parts[left][1], mode: position}),
            (0.15, {left + 1: parts[left + 1][1], mode: position}),
            (-0.03, {left: parts[left][2], left + 1: parts[left + 1][2]}),
        ]
    middle = (qubits - 1) // 2
    system = system_of(
        "chain", (levels,) * (2 * qubits - 1), hamiltonian, (1, {middle: parts[middle][1]})
    )
    return started(system, 5.0, kets=True)


def applied(terms, state, dims):
    """A sum of terms on a ket or a matrix, in NumPy, one factor at a time."""
    total = 0
    for term in terms:
        part = state.reshape(*dims, -1)
        for mode, factor in enumerate(term.factors):
            if factor is not None:
                part = np.moveaxis(np.tensordot(factor, part, (1, mode)), 0, mode)
        total = total + term.coefficient_ghz * part.reshape(state.shape)
    return total


def adjoint(terms):
    return [
        TensorTerm(
            np.conj(term.coefficient_ghz),
            tuple(None if factor is None else factor.conj().T for factor in term.factors),
        )
        for term in terms
    ]


# The right-hand side as products of factors, first to last in the order they act:
# (coefficient, [(matrix, mode, side)], whether the drive's value multiplies it).


class Rhs:
    def __init__(self, system, request):
        self.system, self.request = system, request
        normalized = normalize_input(system, request)
        self.prepared = prepare_dynamics(system, normalized)
        self.dims, self.kets = system.dimensions, request.kets
        amplitude = normalized.drive_amplitudes_ghz["drive"]
        initial = self.prepared.initial_state(normalized)
        self.initial = initial[:, None] if self.kets else initial
        # Modes with more relaxation channels than levels.
        channels = [
            m for c in self.prepared.collapse for m, f in enumerate(c[0].factors) if f is not None
        ]
        self.relaxing = tuple(m for m in set(channels) if channels.count(m) > self.dims[m])
        self.timed = request.frame is None
        if self.timed:
            carrier = request.carriers["drive"]
            angular = 2 * np.pi * carrier.frequency_ghz
            self.value = lambda t: amplitude * math.cos(angular * t + carrier.phase_rad)
        else:
            self.value = lambda t: amplitude

    def products(self):
        """As the adapter sends them, with an identity on every mode a term leaves alone."""

        def factors(term, side, adjoint=False):
            for mode, factor in enumerate(term.factors):
                factor = np.eye(self.dims[mode]) if factor is None else factor
                yield (factor.conj().T if adjoint else factor), mode, side

        scale = 1 if self.timed else self.value(0)
        terms = [(term, False) for term in self.prepared.hamiltonian]
        terms += [(term, True) for term in self.prepared.drives["drive"]]
        for term, driven in terms:
            weight = 2j * np.pi * term.coefficient_ghz * (scale if driven else 1)
            for side in (KET,) if self.kets else (KET, BRA):
                yield (
                    (weight if side else -weight),
                    list(factors(term, side)),
                    driven and self.timed,
                )
        for collapse in self.prepared.collapse:
            for a in collapse:
                for b in collapse:
                    weight = a.coefficient_ghz * np.conj(b.coefficient_ghz)
                    right, dagger = list(factors(a, KET)), list(factors(b, BRA, True))
                    yield weight, right + dagger, False
                    yield -weight / 2, right + list(factors(b, KET, True)), False
                    yield -weight / 2, dagger + list(factors(a, BRA)), False

    def reference(self, state, t):
        """The same right-hand side in NumPy, for a ket or a Hermitian matrix."""
        energy = applied(self.prepared.hamiltonian, state, self.dims)
        energy = energy + self.value(t) * applied(self.prepared.drives["drive"], state, self.dims)
        half, jumps = -2j * np.pi * energy, 0
        for collapse in self.prepared.collapse:
            lowered = applied(collapse, state, self.dims)
            half -= applied(adjoint(collapse), lowered, self.dims) / 2
            jumps = jumps + applied(collapse, lowered.conj().T, self.dims)
        return half if self.kets else half + half.conj().T + jumps


def halved(products):
    """The part that makes the whole once its adjoint is added, for a Hermitian matrix."""
    for weight, factors, driven in products:
        sides = {side for _, _, side in factors}
        if sides != {BRA}:
            yield weight / len(sides), factors, driven


def simplify(products, *, combine=(), pairs=False, merge=True):
    """Drop identities, multiply factors on one mode and side, and add up terms on one mode.

    Both sides of a mode in ``combine`` become one ket-bra operator, which then also holds the
    mode's own terms. With ``pairs``, each two-mode term becomes one two-mode operator. Without
    ``merge``, only the modes in ``combine`` are put together.
    """
    alone, kept = {}, []

    def add(key, matrix, driven):
        parts = alone.setdefault(key, [None, None])
        parts[driven] = matrix if parts[driven] is None else parts[driven] + matrix

    for weight, factors, driven in products:
        factors = [f for f in factors if not np.array_equal(f[0], np.eye(len(f[0])))]
        if not factors:
            raise ValueError("a scaled identity contributes and must be kept")
        modes = {mode for _, mode, _ in factors}
        if not merge and not (len(modes) == 1 and modes <= set(combine)):
            kept.append((weight, [(m, ((mode, side),)) for m, mode, side in factors], driven))
            continue
        local = {}
        for matrix, mode, side in factors:
            before = local.get((mode, side))
            if before is not None:
                matrix = before @ matrix if side else matrix @ before
            local[mode, side] = matrix
        if len(modes) == 1 and modes <= set(combine):
            (mode,) = modes
            eye = np.eye(len(factors[0][0]))
            left, right = local.get((mode, KET), eye), local.get((mode, BRA), eye)
            both = np.einsum("ai,jb->ajib", left, right)
            add(((mode, KET), (mode, BRA)), weight * both, driven)
        elif len(local) == 1:
            ((key, matrix),) = local.items()
            add((key,), weight * matrix, driven)
        elif pairs and len({side for _, side in local}) == 1 and len(local) == 2:
            (k1, first), (k2, second) = local.items()
            both = np.einsum("ai,bj->abij", first, second)
            kept.append((weight, [(both, (k1, k2))], driven))
        else:
            kept.append((weight, [(matrix, (key,)) for key, matrix in local.items()], driven))
    return alone, kept


# cuDensityMat operators


def narrow_storage(matrix):
    """By diagonals if only the main one and its neighbours are occupied; two levels stay dense.

    An action with any other diagonal cannot be recorded. cuDensityMat then copies a list from
    CPU memory in every action and frees it, so a replay reads freed memory and is wrong.
    """
    near = np.array_equal(matrix, np.triu(np.tril(matrix, 1), -1))
    return "Dia" if len(matrix) > 2 and near else "Dense"


def on_gpu(matrices, storage):
    """An elementary operator for the first matrix, and the others' arrays laid out like it."""
    size = len(matrices[0])
    if matrices[0].ndim == 2:
        pattern = sum(abs(matrix) for matrix in matrices)
        if storage(pattern) == "Dia":
            offsets = [k for k in range(1 - size, size) if np.any(np.diag(pattern, k))]
            arrays = []
            for matrix in matrices:
                array = np.zeros((size, len(offsets)), complex, order="F")
                for column, offset in enumerate(offsets):
                    diagonal = np.diag(matrix, offset)
                    array[: len(diagonal), column] = diagonal
                arrays.append(cp.asarray(array, order="F"))
            return cd.MultidiagonalOperator(arrays[0], offsets), arrays
    arrays = [cp.asarray(np.asarray(matrix, complex), order="F") for matrix in matrices]
    return cd.DenseOperator(arrays[0]), arrays


# A mode's constant part plus its drive, whose value the GPU reads when it gets there.
FILL = cp.ElementwiseKernel(
    "T constant, T driven, raw float64 numbers, int32 at",
    "T out",
    "out = constant + numbers[at] * driven",
)


def counted(operator, numbers=None):
    """An operator with its size, and the numbers its GPU callbacks read, if it has them."""
    products = [factors for term in operator.terms for factors in term.terms]
    return SimpleNamespace(
        operator=operator,
        numbers=numbers,
        products=len(products),
        factors=sum(map(len, products)),
    )


def build(rhs, alone, kept, *, cpu_drive=False, storage=local_storage):
    """An operator whose products are all in one term.

    A GPU callback adds the drive into its mode's operator. It reads the drive's value from
    ``numbers``, which holds the step and then a value for each stage; the time passed to an
    action is the stage. With ``cpu_drive``, the value comes from a CPU callback instead.
    """
    terms, numbers = [], cp.zeros(1 + STAGES)

    def append(weight, factors, driven=False):
        if driven:
            weight = (complex(weight), cd.CPUCallback(lambda t, _: rhs.value(t)))
        operands = [
            (operator, tuple(mode for mode, _ in key), tuple(side for _, side in key))
            for operator, key in factors
        ]
        terms.append(cd.tensor_product(*operands, coeff=weight, dtype="complex128"))

    def filled(constant, driven):
        """An operator that holds a mode's constant part and its drive."""
        constant = np.zeros_like(driven) if constant is None else constant
        operator, arrays = on_gpu([constant, driven], storage)

        def fill(stage, _, out):
            out = out[..., 0] if out.ndim > arrays[0].ndim else out
            FILL(*arrays, numbers, 1 + int(stage), out)

        callback = cd.GPUCallback(fill, is_inplace=True)
        if isinstance(operator, cd.MultidiagonalOperator):
            return cd.MultidiagonalOperator(arrays[0], operator.offsets, callback=callback)
        return cd.DenseOperator(arrays[0], callback=callback)

    for key, (constant, driven) in alone.items():
        if driven is not None and not cpu_drive:
            append(1, [(filled(constant, driven), key)])
            continue
        for matrix, is_driven in ((constant, False), (driven, True)):
            if matrix is not None:
                append(1, [(on_gpu([matrix], storage)[0], key)], is_driven)
    for weight, factors, driven in kept:
        if driven and not cpu_drive:
            ((matrix, key),) = factors  # These models drive one mode.
            append(1, [(filled(None, weight * matrix), key)])
        else:
            append(weight, [(on_gpu([m], storage)[0], key) for m, key in factors], driven)
    operator = cd.Operator(rhs.dims)
    total, *others = terms
    for term in others:
        total += term
    operator.append(total)
    return counted(operator, None if rhs.timed and cpu_drive else numbers)


def adapter_form(ctx, rhs):
    """The operator that the adapter sends, or for kets, which it refuses, the same products."""
    if rhs.kets:
        products = [
            (weight, [(matrix, ((mode, side),)) for matrix, mode, side in factors], driven)
            for weight, factors, driven in rhs.products()
        ]
        return build(rhs, {}, products, cpu_drive=True)

    class Sent(Exception):
        pass

    def stop(operator, *_):
        raise Sent(operator)

    try:
        with (
            mock.patch.object(cd.Operator, "compute_action", stop),
            mock.patch.object(cd, "WorkStream", lambda **_: ctx),
        ):
            CuQuantumIntegrator().evolve(rhs.system, rhs.request)
    except Sent as sent:
        return counted(sent.args[0], None if rhs.timed else cp.zeros(1 + STAGES))


# Calls

# Without parameters, every action uploads an empty array, which cannot be recorded.
NO_PARAMETERS = cp.zeros((1, 1), order="F")


def recorded(ctx, order):
    """Record the GPU work that ``order`` puts on the stream; the result replays it.

    Nothing runs while recording, and CUDA allows no wait then, so ``blocking`` is off. Each
    cuQuantum object later waits for the last call that used it, which fails for a recorded
    one, so the calls run once more afterwards.

    A replay writes to the same memory as the recorded calls, freed or not. So the replay keeps
    ``order``, with its arrays, and a memory pool of its own that holds the workspace and the
    temporary arrays CuPy's kernels take.
    """
    memory = cp.cuda.MemoryPool()
    ctx.release_workspace()
    with cp.cuda.using_allocator(memory.malloc):
        order()  # Compiles the kernels and allocates the workspace.
        ctx.stream.synchronize()
        ctx.blocking = False
        ctx.stream.begin_capture()
        try:
            order()
        finally:
            graph = ctx.stream.end_capture()
            ctx.blocking = True
        order()

    def replay(kept=(order, memory)):
        graph.launch(ctx.stream)

    return replay


class Evolution(qt.QobjEvo):
    """The right-hand side in the form QuTiP's integrator calls."""

    def __init__(self, operator):
        super().__init__(qt.qeye(1))
        self.operator, self.actions = operator, 0

    def matmul_data(self, t, state, out=None, scale=1.0):
        self.operator.compute_action(t, NO_PARAMETERS, state.base, out.base)
        self.actions += 1
        return out


def by_qutip(ctx, rhs, built, duration, first_step):
    """A solve by QuTiP's Verner 7 loop, with cuDensityMat as released."""
    options = {"rtol": RTOL, "atol": ATOL, "nsteps": 100_000}
    options |= {"interpolate": False, "first_step": first_step}
    state = gpu_state(rhs, rhs.initial).base
    built.operator.prepare_action(ctx, state, state)

    def solve():
        evolution = Evolution(built.operator)
        integrator = IntegratorVern7(evolution, options)
        integrator.set_state(0.0, gpu_state(rhs, rhs.initial))
        _, final = integrator.integrate(duration)
        ctx.stream.synchronize()
        return final.base.storage, evolution.actions

    return solve


def stages(weights, mirrored):
    """A weighted sum of the stages in C++; mirrored, each stage also adds its adjoint."""
    stage = "(k{0}[i] + conj(k{0}[m]))" if mirrored else "k{0}[i]"
    return " + ".join(f"{w!r} * {stage.format(k)}" for k, w in enumerate(weights.tolist()) if w)


@cache
def step_kernels(mirrored):
    """One kernel for the state each stage acts on, and one for the new state and its error."""
    inputs = ", ".join(["T y", *(f"raw T k{k}" for k in range(STAGES)), "raw float64 h, int64 n"])
    where = "ptrdiff_t m = i / n + (i % n) * n;" if mirrored else ""
    ahead = [
        cp.ElementwiseKernel(
            inputs, "T s, T out", f"{where} s = y + h[0] * ({stages(row, mirrored)}); out = 0"
        )
        for row in A[1:]
    ]
    end = f"""{where} s = y + h[0] * ({stages(B, mirrored)});
        e = norm(h[0] * ({stages(E, mirrored)}) / ({ATOL} + {RTOL} * abs(s)));"""
    return ahead, cp.ElementwiseKernel(inputs, "T s, float64 e", end)


TOTAL = cp.ReductionKernel("float64 x", "float64 total", "x", "a + b", "total = a", "0")


def by_stages(ctx, rhs, built, duration, first_step, *, record, mirrored=False):
    """The same steps, with one kernel for each stage's additions; recorded, one order a step."""
    runtime, stream, size = cp.cuda.runtime, ctx.stream, rhs.initial.size
    state, *k, y, new = (gpu_state(rhs, np.zeros_like(rhs.initial)).base for _ in range(3 + STAGES))
    numbers, error = cupyx.zeros_pinned(1 + STAGES), cupyx.zeros_pinned(1)
    errors, total = cp.zeros(size), cp.zeros(())
    built.operator.prepare_action(ctx, y, new)
    ahead, end = step_kernels(mirrored)
    inputs = [*(stage.storage for stage in k), built.numbers, math.prod(rhs.dims)]

    def step(y, new):
        runtime.memcpyAsync(
            built.numbers.data.ptr,
            numbers.ctypes.data,
            numbers.nbytes,
            runtime.memcpyHostToDevice,
            stream.ptr,
        )
        k[0].storage.fill(0)
        built.operator.compute_action(0, NO_PARAMETERS, y, k[0])
        for stage, add in enumerate(ahead, 1):
            add(y.storage, *inputs, state.storage, k[stage].storage)
            built.operator.compute_action(stage, NO_PARAMETERS, state, k[stage])
        end(y.storage, *inputs, new.storage, errors)
        TOTAL(errors, out=total)
        runtime.memcpyAsync(
            error.ctypes.data, total.data.ptr, 8, runtime.memcpyDeviceToHost, stream.ptr
        )

    ends = (y, new)
    order = [lambda: step(y, new), lambda: step(new, y)]
    if record:
        order = [recorded(ctx, one) for one in order]

    def solve():
        t, safe, at, actions = 0.0, first_step, 0, 0
        y.storage[:] = gpu_state(rhs, rhs.initial).base.storage
        while t < duration:
            left = duration - t
            taken = left if left <= safe else left / (int(left / safe) + 1)
            numbers[:] = [taken, *(rhs.value(t + c * taken) for c in C)]
            order[at]()
            stream.synchronize()
            actions += STAGES
            size_of_error = math.sqrt(error[0] / size)
            factor = 0.9 * size_of_error ** (-1 / 8) if size_of_error else 10
            safe = taken * min(10, max(0.2, factor))
            if size_of_error < 1:
                t, at = duration if taken == left else t + taken, 1 - at
        return ends[at].storage, actions

    return solve


# Measurements


def gpu_state(rhs, array):
    return qcu.CuState(cp.asarray(array), hilbert_dims=tuple(rhs.dims))


def random_state(rhs):
    rng, size = np.random.default_rng(1), math.prod(rhs.dims)
    if rhs.kets:
        state = rng.standard_normal(size) + 1j * rng.standard_normal(size)
        return (state / np.linalg.norm(state))[:, None]
    state = rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    return (state + state.conj().T) / size


def median_us(call, wait, *, calls=1, repeats=25):
    call()
    wait()
    taken = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            call()
        wait()
        taken.append(time.perf_counter() - start)
    return round(float(np.median(taken)) / calls * 1e6, 1)


def checked(name, found, wanted, limit=1e-11):
    """The largest relative difference; one above the limit, or not finite, is an error."""
    error = float(np.max(abs(found - wanted)) / np.max(abs(wanted)))
    if not error <= limit:
        raise RuntimeError(f"{name}: differs from the reference by {error}")
    return float(f"{error:.1e}")


def timed_action(ctx, act, output, result, wanted):
    """The GPU's work for one action, from recorded ones; what a replay computes is checked."""
    wait = ctx.stream.synchronize
    replay = recorded(ctx, lambda: [act() for _ in range(8)])
    taken = round(median_us(replay, wait) / 8, 1)
    output.storage.fill(0)
    replay()
    checked("a replayed action", result() / 8, wanted)  # Each action adds to the output.
    return taken


def measure_action(ctx, rhs, built, state, wanted, t=0.7, mirrored=False):
    x, y = gpu_state(rhs, state), gpu_state(rhs, np.zeros_like(state))
    if built.numbers is not None:
        built.numbers[1] = rhs.value(t)
    built.operator.prepare_action(ctx, x.base, y.base)

    def act():
        built.operator.compute_action(t, NO_PARAMETERS, x.base, y.base)

    def result():
        found = y.to_array()
        return found + found.conj().T if mirrored else found

    act()
    row = {"products": built.products, "factors": built.factors}
    row["error"] = checked("an action", result(), wanted)
    row["released_us"] = median_us(act, ctx.stream.synchronize, calls=8)
    if built.numbers is not None:
        row["recorded_us"] = timed_action(ctx, act, y.base, result, wanted)
    return row


def built_forms(rhs, adapter):
    """Each way of building the operator; all but the alternative add to the one before."""
    products = list(rhs.products())
    yield "adapter", adapter
    yield "without identities", build(rhs, *simplify(products, merge=False))
    if rhs.relaxing:
        parts = simplify(products, merge=False, combine=rhs.relaxing)
        yield "relaxation combined", build(rhs, *parts)
    best = simplify(products, combine=rhs.relaxing)
    yield "merged per mode", build(rhs, *best)
    yield "narrow by diagonals", build(rhs, *best, storage=narrow_storage)
    if max(rhs.dims) <= 8:
        pairs = simplify(products, combine=rhs.relaxing, pairs=True)
        yield "alternative: two-mode couplings", build(rhs, *pairs, storage=narrow_storage)


def measure_operators(ctx, rhs, adapter):
    state = random_state(rhs)
    wanted = rhs.reference(state, 0.7)
    rows = {}
    for name, built in built_forms(rhs, adapter):
        rows[name] = measure_action(ctx, rhs, built, state, wanted)
        print(f"  {name}: {rows[name]}", flush=True)
    if not rhs.kets:
        half = simplify(halved(rhs.products()), combine=rhs.relaxing)
        built, name = build(rhs, *half, storage=narrow_storage), "half, to be mirrored"
        rows[name] = measure_action(ctx, rhs, built, state, wanted, mirrored=True)
        print(f"  {name}: {rows[name]}", flush=True)
    return rows


def measure_storage(ctx):
    """One factor on a ket of about 131,000 amplitudes, dense or with so many diagonals; more
    than three cannot be recorded (see ``narrow_storage``)."""
    rng, rows = np.random.default_rng(1), []
    for levels in (2, 3, 4, 8, 16, 32, 64, 128):
        dims, row = (levels, 2**14 // levels, 8), {"levels": levels}
        ket = rng.standard_normal(math.prod(dims)) + 1j * rng.standard_normal(math.prod(dims))
        x, y = (cd.DensePureState(ctx, dims, 1, "complex128") for _ in range(2))
        x.attach_storage(cp.asarray(ket))
        y.attach_storage(cp.zeros_like(x.storage))
        for diagonals in (0, 1, 2, 3):
            if diagonals > levels:
                continue
            operator = np.zeros((levels, levels), complex)
            for offset in sorted(range(1 - levels, levels), key=abs)[: diagonals or None]:
                operator += np.diag(rng.standard_normal(levels - abs(offset)), offset)
            rhs = SimpleNamespace(dims=dims, timed=False)
            kind = "Dia" if diagonals else "Dense"
            name = f"{diagonals}_diagonals_us" if diagonals else "dense_us"
            built = build(
                rhs, {((0, KET),): [operator, None]}, [], storage=lambda _, kind=kind: kind
            )
            y.storage[:] = 0
            built.operator.prepare_action(ctx, x, y)

            def act(operator=built.operator):
                operator.compute_action(0, NO_PARAMETERS, x, y)

            def result():
                return cp.asnumpy(y.storage).ravel()

            act()
            wanted = np.tensordot(operator, ket.reshape(dims, order="F"), 1).ravel(order="F")
            checked(f"{levels} levels, {name}", result(), wanted)
            row[name] = timed_action(ctx, act, y, result, wanted)
        rows.append(row)
        print(f"  {row}", flush=True)
    return rows


def measure_relaxation(ctx):
    """From how many channels on a subsystem one ket-bra operator is faster."""
    rows = []
    for levels in (4, 6, 8, 12, 16, 24):
        row = {"levels": levels, "one_by_one_us": {}}
        for channels in (1, 2, 4, 8, 16, 32, levels * (levels - 1)):
            if channels > levels * (levels - 1):
                continue
            rhs = Rhs(*lab_readout(levels, 30, channels))
            state = random_state(rhs)
            wanted, products = rhs.reference(state, 0.7), list(rhs.products())

            def taken(combine, rhs=rhs, state=state, wanted=wanted, products=products):
                parts = simplify(products, combine=combine)
                built = build(rhs, *parts, storage=narrow_storage)
                return measure_action(ctx, rhs, built, state, wanted)["recorded_us"]

            row["one_by_one_us"][channels] = taken(())
        row["combined_us"] = taken((0,))
        rows.append(row)
        print(f"  {row}", flush=True)
    return rows


def measure_compiling():
    """A step's kernels, compiled as on a machine where CuPy has none cached."""
    start, taken = time.perf_counter(), {}
    k, h = [cp.zeros(4, complex) for _ in range(STAGES + 2)], cp.zeros(1 + STAGES)
    with mock.patch.dict(os.environ, CUPY_CACHE_IN_MEMORY="1"):  # Not from CuPy's disk cache.
        for name, mirrored in (("whole_s", False), ("half_mirrored_s", True)):
            ahead, end = step_kernels(mirrored)
            for add in ahead:
                add(*k[:-1], h, 2, k[-1], cp.zeros(4, complex))
            end(*k[:-1], h, 2, k[-1], cp.zeros(4))
            taken[name] = round(time.perf_counter() - start, 2)
            start = time.perf_counter()
    print(f"compiling: {taken}", flush=True)
    return taken


def measure_steps(ctx, rhs, duration, adapter):
    """Whole solves by the same Verner 7 steps, differing in operators and in how they are run."""
    products, narrow = list(rhs.products()), {"storage": narrow_storage}
    local = simplify(products, merge=False, combine=rhs.relaxing)
    best = simplify(products, combine=rhs.relaxing)
    solves = {
        "as the adapter": (by_qutip, adapter, {}),
        "local factors": (by_qutip, build(rhs, *local, cpu_drive=True), {}),
        "best operators": (by_qutip, build(rhs, *best, **narrow, cpu_drive=True), {}),
        "one kernel per stage": (by_stages, build(rhs, *best, **narrow), {"record": False}),
        "recorded": (by_stages, build(rhs, *best, **narrow), {"record": True}),
    }
    if not rhs.kets:
        half = simplify(halved(products), combine=rhs.relaxing)
        options = {"record": True, "mirrored": True}
        solves["recorded, half mirrored"] = (by_stages, build(rhs, *half, **narrow), options)
    rows, first = {}, None
    for name, (kind, built, options) in solves.items():
        start = time.perf_counter()
        solve = kind(ctx, rhs, built, duration, duration / 200, **options)
        prepared, taken, errors, actions = time.perf_counter() - start, [], [], set()
        for _ in range(3):
            start = time.perf_counter()
            final, count = solve()
            taken.append(time.perf_counter() - start)
            final = cp.asnumpy(final)
            first = final if first is None else first
            errors.append(checked(name, final, first, 1e-9))
            actions.add(count)
        (count,) = actions  # Every repetition takes the same steps.
        rows[name] = {
            "solve_s": round(min(taken), 4),
            "actions": count,
            "us_per_action": round(min(taken) / count * 1e6, 1),
            "final_state_difference": max(errors),
        }
        if options.get("record"):
            rows[name]["recording_s"] = round(prepared, 4)
        print(f"  {name}: {rows[name]}", flush=True)
    if len({row["actions"] for row in rows.values()}) != 1:
        raise RuntimeError("the solves took different steps")
    return rows


def measure_expectations(ctx, rhs):
    """One observable per call: a one-mode operator on a state kept on the GPU."""
    state = random_state(rhs)
    x, wait = gpu_state(rhs, state), ctx.stream.synchronize
    ((mode, matrix),) = [
        (m, f) for m, f in enumerate(rhs.system.drive_terms["drive"][0].factors) if f is not None
    ]
    matrix = matrix + np.diag(np.arange(rhs.dims[mode]))
    factors = [None] * len(rhs.dims)
    factors[mode] = matrix
    after = applied([TensorTerm(1, tuple(factors))], state, rhs.dims)
    wanted = np.vdot(state, after) if rhs.kets else np.trace(after)
    row = {}

    def record(name, value, call, **options):
        checked(name, complex(value), wanted)
        row[name] = median_us(call, wait, **options)

    size = math.prod(rhs.dims)
    if size <= 1000:
        full = np.eye(1)
        for m, dimension in enumerate(rhs.dims):
            full = np.kron(full, matrix if m == mode else np.eye(dimension))
        row["download_us"] = median_us(x.to_array, wait, repeats=9)
        host = (state[:, 0] if rhs.kets else state,)

        def on_host():
            return expectations_from_states(host, {"o": full})["o"][0]

        record("host_us", on_host(), on_host, repeats=9)
    else:
        row["full_observable_gib"] = round(size**2 * 16 / 2**30, 1)

    local = qcu.CuOperator(
        qt.Qobj(matrix, dtype=local_storage(matrix)).data,
        mode=(mode,),
        hilbert_dims=tuple(rhs.dims),
    )
    dims = [list(rhs.dims)] * 2
    released = qcu.CuQobjEvo(qt.QobjEvo(qt.Qobj(local, dims=dims)))
    record("e_ops_us", released.expect_data(0, x), lambda: released.expect_data(0, x))

    # On the workspace that an action also uses.
    observable = cd.Operator(rhs.dims)
    observable.append(
        cd.tensor_product((on_gpu([matrix], narrow_storage)[0], (mode,)), dtype="complex128")
    )
    observable.prepare_expectation(ctx, x.base)

    def direct():
        return observable.compute_expectation(0.0, None, x.base)[0]

    direct()
    built = build(rhs, *simplify(rhs.products(), combine=rhs.relaxing), cpu_drive=True)
    y = gpu_state(rhs, np.zeros_like(state))
    built.operator.prepare_action(ctx, x.base, y.base)
    built.operator.compute_action(0.7, NO_PARAMETERS, x.base, y.base)
    checked("an action after an expectation value", y.to_array(), rhs.reference(state, 0.7))
    record("direct_us", direct(), direct, calls=8)
    print(f"  {row}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    started_at = time.perf_counter()
    stream = cp.cuda.Stream()  # CUDA records no graph on the default stream.
    stream.use()
    ctx = cd.WorkStream(stream=stream)
    # Each with how long to evolve it, in ns, for a hundred steps or so.
    models = {
        "rotating readout, 5 x 60": (rotating_readout(60), 4.0),
        "lab readout, 4 x 50": (lab_readout(4, 50), 0.3),
        "lab readout, 6 x 50": (lab_readout(6, 50), 0.3),
        "lab readout, 6 x 150": (lab_readout(6, 150), 0.1),
        "chain of kets, 3 modes x 8": (chain(2, 8), 1.0),
        "chain of kets, 5 modes x 6": (chain(3, 6), 1.0),
        "chain of kets, 9 modes x 4": (chain(5, 4), 1.0),
        "chain of kets, 13 modes x 2": (chain(7, 2), 2.0),
    }
    result = {
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "versions": {
            name: version(name)
            for name in ("cuquantum-python-cu13", "cudensitymat-cu13", "cupy-cuda13x")
            + ("qutip", "qutip-cuquantum", "scqubits")
        },
        "compiling": measure_compiling(),
        "models": {},
    }
    for name, (model, duration) in models.items():
        rhs = Rhs(*model)
        print(f"{name}: dimension {math.prod(rhs.dims)}", flush=True)
        adapter = adapter_form(ctx, rhs)
        with qcu.CuQuantumBackend(ctx):
            rows = {
                "dimension": math.prod(rhs.dims),
                "state": "ket" if rhs.kets else "density matrix",
                "operators": measure_operators(ctx, rhs, adapter),
                "steps": measure_steps(ctx, rhs, duration, adapter),
                "expectation": measure_expectations(ctx, rhs),
            }
        result["models"][name] = rows
    with qcu.CuQuantumBackend(ctx):
        print("storage", flush=True)
        result["storage"] = measure_storage(ctx)
        print("relaxation", flush=True)
        result["relaxation"] = measure_relaxation(ctx)
    result["seconds"] = round(time.perf_counter() - started_at)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
