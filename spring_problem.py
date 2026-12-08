from dataclasses import dataclass


@dataclass
class Values:
    t1: float
    t2: float
    t3: float


def get_spring_bounds():
    lb = Values(0.05, 0.25, 2.0)
    ub = Values(2.0, 1.30, 15.0)
    return lb, ub


def spring_objective(v: Values) -> float:
    return (v.t3 + 2.0) * v.t2 * (v.t1 ** 2)


def spring_constraints(v: Values) -> list[float]:
    g1 = 1.0 - ((v.t2 ** 2) * v.t3) / (71785.0 * (v.t1 ** 4))

    numerador = 4.0 * (v.t2 ** 2) - (v.t1 * v.t2)
    denominador_a = 12566.0 * (v.t2 * (v.t1 ** 3) - (v.t1 ** 4))
    denominador_b = 5108.0 * (v.t1 ** 2)
    g2 = (numerador / denominador_a) + (1.0 / denominador_b) - 1.0

    g3 = 1.0 - (140.45 * v.t1) / ((v.t2 ** 2) * v.t3)
    g4 = ((v.t1 + v.t2) / 1.5) - 1.0

    return [g1, g2, g3, g4]


def evaluate_spring(v: Values) -> tuple[float, float]:
    f = spring_objective(v)
    restricciones = spring_constraints(v)

    phi = 0.0
    for g in restricciones:
        if g > 0.0:
            phi = phi + (g ** 2)

    return f, phi