"""How to build operators for cuDensityMat and call it, on the GPU only.

Run with .venv-runner/bin/python tests/probes/cudensitymat_usage.py --output FILE, on an
otherwise idle GPU. It compares ways of using cuDensityMat with each other, never with a CPU
engine, and changes no installed package: other call paths are patched in while they are timed.

- operators: one action (right-hand side) for each way of building the same operator
- storage: a factor held as a matrix or by its diagonals
- relaxation: a subsystem's relaxation channels one by one, or as one ket-bra operator
- drives: a carrier's value from a CPU callback, or from a GPU callback that fills its operator;
  rewriting the operator's array between actions is timed too, but cuQuantum Python documents
  that as undefined behaviour, so no solve uses it
- steps: QuTiP's Verner 7 with cuDensityMat called as released, or queued without waiting
- expectations: from downloaded states, through e_ops, or queued

Every action and expectation value is checked against NumPy, applying the model's factors to
the same random state; every solve is checked against the one that runs as the adapter does.
Density matrices use the operator that the adapter itself builds. It refuses kets, so for them
the same products are built here, in one term. QuTiP's ket solver puts the drive in a term of its
own, which makes no measurable difference.
"""

import argparse
import json
import math
import time
from collections import Counter
from contextlib import nullcontext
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
from cuquantum.bindings import cudensitymat as cudm
from cuquantum.densitymat.state import State
from qutip.solver.integrator import IntegratorVern7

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


def started(system, frequency, frame=None, **options):
    ket = np.zeros(math.prod(system.dimensions), complex)
    ket[0] = 1
    return system, EvolutionInput(
        ket,
        np.array([0.0, 1.0]),
        drive_amplitudes_ghz={"drive": 0.03},
        carriers={"drive": Carrier(frequency, 0.4)},
        frame=frame,
        rtol=1e-7,
        atol=1e-9,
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
    """The bundled readout example with more photons, in the rotating frame."""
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
    return started(system, 7.0, RotatingFrame({"0": 7.0, "1": 7.0}, rwa=True))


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
        self.initial = self.prepared.initial_state(normalized)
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


def simplify(products, *, combine=(), pairs=False, merge=True):
    """Drop identities, multiply factors on one mode and side, and add up terms on one mode.

    Both sides of a mode in ``combine`` become one ket-bra operator, which then also holds the
    mode's own terms. With ``pairs``, each two-mode term becomes one two-mode operator.
    """
    alone, kept = {}, []

    def add(key, matrix, driven):
        parts = alone.setdefault(key, [None, None])
        parts[driven] = matrix if parts[driven] is None else parts[driven] + matrix

    for weight, factors, driven in products:
        factors = [f for f in factors if not np.array_equal(f[0], np.eye(len(f[0])))]
        if not factors:
            raise ValueError("a scaled identity contributes and must be kept")
        if not merge:
            kept.append((weight, [(m, ((mode, side),)) for m, mode, side in factors], driven))
            continue
        local = {}
        for matrix, mode, side in factors:
            before = local.get((mode, side))
            if before is not None:
                matrix = before @ matrix if side else matrix @ before
            local[mode, side] = matrix
        modes = {mode for mode, _ in local}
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
    """By diagonals up to three, or an eighth of the levels if more; two levels stay dense."""
    size = len(matrix)
    occupied = sum(np.any(np.diag(matrix, offset)) for offset in range(1 - size, size))
    return "Dia" if size > 2 and occupied <= max(3, size // 8) else "Dense"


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


FILL = cp.ElementwiseKernel(
    "T constant, T driven, T value", "T out", "out = constant + value * driven"
)


def counted(operator, rewritten=(), value=None):
    """An operator with its size, and the arrays to rewrite with the drive's value, if any."""
    products = [factors for term in operator.terms for factors in term.terms]
    return SimpleNamespace(
        operator=operator,
        rewritten=rewritten,
        value=value,
        products=len(products),
        factors=sum(map(len, products)),
    )


def build(rhs, alone, kept, *, drive="CPU callback", storage=local_storage):
    """An operator whose products are all in one term."""
    terms, rewritten = [], []

    def append(weight, factors, driven):
        if driven and drive == "constant":
            weight = weight * rhs.value(0.7)
        elif driven:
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
        if drive == "rewritten":
            rewritten.append((*arrays, operator.data[..., 0]))
            return operator

        def fill(t, _, out):
            FILL(*arrays, rhs.value(t), out[..., 0] if out.ndim > arrays[0].ndim else out)

        callback = cd.GPUCallback(fill, is_inplace=True)
        if isinstance(operator, cd.MultidiagonalOperator):
            return cd.MultidiagonalOperator(arrays[0], operator.offsets, callback=callback)
        return cd.DenseOperator(arrays[0], callback=callback)

    for key, (constant, driven) in alone.items():
        if driven is not None and drive in ("GPU callback", "rewritten"):
            append(1, [(filled(constant, driven), key)], False)
            continue
        for matrix, is_driven in ((constant, False), (driven, True)):
            if matrix is not None:
                append(1, [(on_gpu([matrix], storage)[0], key)], is_driven)
    for weight, factors, driven in kept:
        append(weight, [(on_gpu([m], storage)[0], key) for m, key in factors], driven)
    operator = cd.Operator(rhs.dims)
    total, *others = terms
    for term in others:
        total += term
    operator.append(total)
    return counted(operator, rewritten, rhs.value)


def adapter_form(ctx, rhs):
    """The operator that the adapter sends, or for kets, which it refuses, the same products."""
    if rhs.kets:
        products = [
            (weight, [(matrix, ((mode, side),)) for matrix, mode, side in factors], driven)
            for weight, factors, driven in rhs.products()
        ]
        return build(rhs, {}, products)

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
        return counted(sent.args[0])


# Calls


class Released:
    """cuDensityMat through its Python objects, which prepare each call and wait for it."""

    patches = nullcontext

    def __init__(self, ctx, built):
        self.ctx, self.built, self.count = ctx, built, Counter()

    def action(self, t, state, out):
        self.built.operator.compute_action(t, None, state, out)

    def prepare(self, state, out):
        self.built.operator.prepare_action(self.ctx, state, out)


class Queued(Released):
    """The same C calls, prepared once and put on the stream without waiting.

    The GPU reads each number from its slot in pinned memory when it gets there, so a slot is
    written again only after a wait.
    """

    def __init__(self, ctx, built=None):
        super().__init__(ctx, built)
        self.handle, self.stream = ctx._handle._validated_ptr, ctx.stream
        self.slots, self.used = cupyx.zeros_pinned(4096, complex), 0

    def slot(self, value):
        if self.used == len(self.slots):
            self.stream.synchronize()
            self.used = 0
        self.slots[self.used] = value
        self.used += 1
        return self.slots.ctypes.data + 16 * (self.used - 1)

    def prepare(self, state, out):
        super().prepare(state, out)
        self.ctx._maybe_allocate()

    def action(self, t, state, out):
        for constant, driven, array in self.built.rewritten:
            FILL(constant, driven, self.built.value(t), array)
        cudm.operator_compute_action(
            self.handle,
            self.built.operator._ptr,
            t,
            1,
            0,
            0,
            state._ptr,
            out._ptr,
            self.ctx._ptr,
            self.stream.ptr,
        )

    def add(self, state, other, factor=1.0):
        self.count["additions"] += 1
        cudm.state_compute_accumulation(
            self.handle, other._ptr, state._ptr, self.slot(factor), self.stream.ptr
        )

    def scale(self, state, factor):
        self.count["zeroings" if factor == 0 else "scalings"] += 1
        if factor == 0:
            cudm.state_initialize_zero(self.handle, state._ptr, self.stream.ptr)
        else:
            cudm.state_compute_scaling(self.handle, state._ptr, self.slot(factor), self.stream.ptr)

    def norm(self, state):
        self.count["norms"] += 1
        squared = cp.empty(1)
        cudm.state_compute_norm(self.handle, state._ptr, squared.data.ptr, self.stream.ptr)
        return squared

    def patches(self):
        return mock.patch.multiple(
            State,
            inplace_accumulate=lambda state, other, factor=1.0: self.add(state, other, factor),
            inplace_scale=lambda state, factor: self.scale(state, factor),
            norm=lambda state: self.norm(state),
        )


class Evolution(qt.QobjEvo):
    """The right-hand side in the form QuTiP's integrator calls."""

    def __init__(self, calls):
        super().__init__(qt.qeye(1))
        self.calls, self.actions = calls, 0

    def matmul_data(self, t, state, out=None, scale=1.0):
        self.calls.action(t, state.base, out.base)
        self.actions += 1
        return out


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


def measure_action(ctx, rhs, built, state, wanted, t=0.7):
    x, y = gpu_state(rhs, state), gpu_state(rhs, np.zeros_like(state))
    row = {"products": built.products, "factors": built.factors}
    wait = ctx.stream.synchronize
    kinds = (
        {"queued_us": Queued} if built.rewritten else {"released_us": Released, "queued_us": Queued}
    )
    for name, kind in kinds.items():
        calls = kind(ctx, built)
        calls.prepare(x.base, y.base)
        y.base.storage[:] = 0
        calls.action(t, x.base, y.base)
        wait()
        row["error"] = max(checked(name, y.to_array(), wanted), row.get("error", 0))
        row[name] = median_us(lambda: calls.action(t, x.base, y.base), wait, calls=8)
    return row


def built_forms(rhs, adapter):
    """Each way of building the operator; all but the alternatives add to the one before."""
    products = list(rhs.products())
    best = simplify(products, combine=rhs.relaxing)
    narrow = {"storage": narrow_storage}
    yield "adapter", adapter
    yield "without identities", build(rhs, *simplify(products, merge=False))
    if not rhs.kets:
        yield "merged per mode", build(rhs, *simplify(products))
    if rhs.relaxing:
        yield "relaxation combined", build(rhs, *best)
    yield "narrow by diagonals", build(rhs, *best, **narrow)
    if rhs.timed:
        yield "drive by GPU callback", build(rhs, *best, **narrow, drive="GPU callback")
        yield "alternative: constant drive", build(rhs, *best, **narrow, drive="constant")
        yield "unsupported: drive rewritten", build(rhs, *best, **narrow, drive="rewritten")
    if max(rhs.dims) <= 8:
        pairs = simplify(products, combine=rhs.relaxing, pairs=True)
        yield "alternative: two-mode couplings", build(rhs, *pairs, **narrow)


def measure_operators(ctx, rhs, adapter):
    state = random_state(rhs)
    wanted = rhs.reference(state, 0.7)
    rows = {}
    for name, built in built_forms(rhs, adapter):
        rows[name] = measure_action(ctx, rhs, built, state, wanted)
        print(f"  {name}: {rows[name]}", flush=True)
    return rows


def measure_storage(ctx):
    """One factor on a ket of about 131,000 amplitudes, dense or with so many diagonals."""
    rng, rows = np.random.default_rng(1), []
    for levels in (2, 3, 4, 8, 16, 32, 64, 128):
        dims, row = (levels, 2**14 // levels, 8), {"levels": levels}
        ket = rng.standard_normal(math.prod(dims)) + 1j * rng.standard_normal(math.prod(dims))
        x, y = (cd.DensePureState(ctx, dims, 1, "complex128") for _ in range(2))
        x.attach_storage(cp.asarray(ket))
        y.attach_storage(cp.zeros_like(x.storage))
        for diagonals in (0, 1, 2, 3, 4, 8, 16, 32):
            if diagonals > levels:
                continue
            operator = np.zeros((levels, levels), complex)
            for offset in sorted(range(1 - levels, levels), key=abs)[: diagonals or None]:
                operator += np.diag(rng.standard_normal(levels - abs(offset)), offset)
            rhs = SimpleNamespace(dims=dims, value=None)
            kind = "Dia" if diagonals else "Dense"
            name = f"{diagonals}_diagonals_us" if diagonals else "dense_us"
            built = build(
                rhs, {((0, KET),): [operator, None]}, [], storage=lambda _, kind=kind: kind
            )
            calls = Queued(ctx, built)
            calls.prepare(x, y)
            y.storage[:] = 0
            calls.action(0, x, y)
            wanted = np.tensordot(operator, ket.reshape(dims, order="F"), 1).ravel(order="F")
            checked(f"{levels} levels, {name}", cp.asnumpy(y.storage).ravel(), wanted)
            row[name] = median_us(lambda: calls.action(0, x, y), ctx.stream.synchronize, calls=8)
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
                built = build(rhs, *parts, drive="GPU callback", storage=narrow_storage)
                return measure_action(ctx, rhs, built, state, wanted)["queued_us"]

            row["one_by_one_us"][channels] = taken(())
        row["combined_us"] = taken((0,))
        rows.append(row)
        print(f"  {row}", flush=True)
    return rows


def measure_calls(ctx, rhs):
    """What the integrator calls between actions: as released, and queued."""
    state = random_state(rhs)
    x, y = gpu_state(rhs, state), gpu_state(rhs, state)
    queued, wait, row = Queued(ctx), ctx.stream.synchronize, {}
    for name, call in {
        "addition": lambda: y.base.inplace_accumulate(x.base, 1e-9),
        "zeroing": lambda: y.base.inplace_scale(0),
        "copy": lambda: x.copy(),
        "error norm": lambda: qt.core.data.ode.wrmn_error(y, x, 1e-9, 1e-7),
    }.items():
        row[name] = {"released_us": median_us(call, wait, calls=20)}
        with queued.patches():
            row[name]["queued_us"] = median_us(call, wait, calls=20)
    print(f"  {row}", flush=True)
    return row


def measure_steps(ctx, rhs, duration, adapter):
    """Whole solves by QuTiP's Verner 7, differing only in operators and in how they are called."""
    best = simplify(list(rhs.products()), combine=rhs.relaxing)
    options = {"rtol": 1e-7, "atol": 1e-9, "nsteps": 100_000}
    initial = rhs.initial[:, None] if rhs.kets else rhs.initial
    rows, first = {}, None
    for name, kind, built in (
        ("as the adapter", Released, adapter),
        ("best operators", Released, build(rhs, *best, storage=narrow_storage)),
        ("queued calls", Queued, adapter),
        ("both", Queued, build(rhs, *best, storage=narrow_storage, drive="GPU callback")),
    ):
        calls = kind(ctx, built)
        calls.prepare(gpu_state(rhs, initial).base, gpu_state(rhs, np.zeros_like(initial)).base)
        taken, errors, actions = [], [], set()
        with calls.patches():
            for _ in range(3):
                evolution = Evolution(calls)
                integrator = IntegratorVern7(evolution, options)
                calls.count.clear()
                start = time.perf_counter()
                integrator.set_state(0.0, gpu_state(rhs, initial))
                _, final = integrator.integrate(duration)
                ctx.stream.synchronize()
                taken.append(time.perf_counter() - start)
                final = final.to_array()
                first = final if first is None else first
                errors.append(checked(name, final, first, 1e-9))
                actions.add(evolution.actions)
        (count,) = actions  # Every repetition takes the same steps.
        if kind is Queued:
            rows["calls"] = dict(calls.count)
        rows[name] = {
            "solve_s": round(min(taken), 4),
            "actions": count,
            "us_per_action": round(min(taken) / count * 1e6, 1),
            "final_state_difference": max(errors),
        }
        print(f"  {name}: {rows[name]}", flush=True)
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

    # Prepared once, beside an action prepared once, on the workspace they share.
    built = build(rhs, *simplify(rhs.products(), combine=rhs.relaxing))
    calls, y = Queued(ctx, built), gpu_state(rhs, np.zeros_like(state))
    observable = cd.Operator(rhs.dims)
    observable.append(
        cd.tensor_product((on_gpu([matrix], narrow_storage)[0], (mode,)), dtype="complex128")
    )
    calls.prepare(x.base, y.base)
    observable.prepare_expectation(ctx, x.base)
    ctx._maybe_allocate()
    values = cp.zeros(1, complex)

    def queued():
        cudm.expectation_compute(
            calls.handle,
            observable._expectation_ptr,
            0.0,
            1,
            0,
            0,
            x.base._ptr,
            values.data.ptr,
            ctx._ptr,
            ctx.stream.ptr,
        )

    y.base.storage[:] = 0
    queued()
    calls.action(0.7, x.base, y.base)
    checked("an action after an expectation value", y.to_array(), rhs.reference(state, 0.7))
    queued()
    wait()
    record("queued_us", values[0], queued, calls=8)
    print(f"  {row}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    started_at = time.perf_counter()
    ctx = cd.WorkStream()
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
                "calls": measure_calls(ctx, rhs),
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
