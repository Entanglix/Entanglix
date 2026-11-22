"""Quantities the readout protocols report; the file is frozen with each run."""


def endpoint_coherence(trajectory):
    """The qubit's normalized coherence at the last time, 2|rho_01|, from `coherence`."""
    return 2 * abs(trajectory.expectations["coherence"][-1])
