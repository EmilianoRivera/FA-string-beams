from dataclasses import dataclass
import math


@dataclass
class BeamValues:
    x1: float
    x2: float
    x3: float
    x4: float


def get_beam_bounds():
    lb = BeamValues(0.1, 0.1, 0.1, 0.1)
    ub = BeamValues(2.0, 10.0, 10.0, 2.0)
    return lb, ub


def beam_objective(v: BeamValues) -> float:
    return 1.10471 * (v.x1 ** 2) * v.x2 + 0.04811 * v.x3 * v.x4 * (14.0 + v.x2)


def beam_constraints(v: BeamValues) -> list[float]:
    P = 6000.0
    L = 14.0
    E = 30000000.0
    G = 12000000.0
    tau_max = 13600.0
    sigma_max = 30000.0
    delta_max = 0.25

    tau_prima = P / (math.sqrt(2.0) * v.x1 * v.x2)
    M = P * (L + (v.x2 / 2.0))
    R = math.sqrt((v.x2 ** 2) / 4.0 + ((v.x1 + v.x3) ** 2) / 4.0)
    J = 2.0 * (
        math.sqrt(2.0)
        * v.x1
        * v.x2
        * ((v.x2 ** 2) / 12.0 + ((v.x1 + v.x3) ** 2) / 4.0)
    )
    tau_biprima = (M * R) / J
    tau = math.sqrt(
        (tau_prima ** 2)
        + 2.0 * tau_prima * tau_biprima * (v.x2 / (2.0 * R))
        + (tau_biprima ** 2)
    )

    sigma = (6.0 * P * L) / (v.x4 * (v.x3 ** 2))
    delta = (4.0 * P * (L ** 3)) / (E * (v.x3 ** 3) * v.x4)
    pc = (
        (4.013 * E * math.sqrt(((v.x3 ** 2) * (v.x4 ** 6)) / 36.0)) / (L ** 2)
    ) * (1.0 - (v.x3 / (2.0 * L)) * math.sqrt(E / (4.0 * G)))

    g1 = tau - tau_max
    g2 = sigma - sigma_max
    g3 = v.x1 - v.x4
    g4 = 0.10471 * (v.x1 ** 2) + 0.04811 * v.x3 * v.x4 * (14.0 + v.x2) - 5.0
    g5 = 0.125 - v.x1
    g6 = delta - delta_max
    g7 = P - pc

    return [g1, g2, g3, g4, g5, g6, g7]


def evaluate_beam(v: BeamValues) -> tuple[float, float]:
    f = beam_objective(v)
    restriccions = beam_constraints(v)

    phi = 0.0
    for g in restriccions:
        if g > 0.0:
            phi = phi + (g ** 2)

    return f, phi