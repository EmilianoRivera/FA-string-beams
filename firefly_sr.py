import math
import random
from beam_problem import BeamValues, evaluate_beam, get_beam_bounds
from spring_problem import Values, evaluate_spring, get_spring_bounds


def is_better(f_i: float, phi_i: float, f_j: float, phi_j: float, pf: float) -> bool:
    """Determina si la luciérnaga j es mejor que la luciérnaga i."""
    ambas_factibles = (phi_i == 0.0) and (phi_j == 0.0)

    if ambas_factibles or (random.random() < pf):
        return f_j < f_i
    else:
        return phi_j < phi_i


def stochastic_ranking(population: list, pf: float) -> list:
    """Ordena la población usando el método de la burbuja estocástica."""
    n = len(population)

    for _ in range(n):
        hubo_intercambio = False

        for j in range(n - 1):
            # Cada elemento es [objeto_dataclass, f, phi]
            f_actual = population[j][1]
            phi_actual = population[j][2]

            f_siguiente = population[j + 1][1]
            phi_siguiente = population[j + 1][2]

            ambas_factibles = (phi_actual == 0.0) and (phi_siguiente == 0.0)

            if ambas_factibles or (random.random() < pf):
                debe_cambiar = f_actual > f_siguiente
            else:
                debe_cambiar = phi_actual > phi_siguiente

            if debe_cambiar:
                temporal = population[j]
                population[j] = population[j + 1]
                population[j + 1] = temporal
                hubo_intercambio = True

        if not hubo_intercambio:
            break

    return population


def run_firefly_spring(pf: float, seed: int) -> dict:
    """Ejecuta el Algoritmo de Luciérnagas para el Resorte usando Values."""
    random.seed(seed)

    n_fireflies = 50
    t_max = 500
    alpha = 1.0
    beta0 = 1.0
    gamma = 0.1
    theta = 0.97

    lb, ub = get_spring_bounds()
    scale = Values(
        t1=abs(ub.t1 - lb.t1),
        t2=abs(ub.t2 - lb.t2),
        t3=abs(ub.t3 - lb.t3),
    )

    fireflies: list[Values] = []
    best_feasible: Values | None = None
    best_feasible_f = float("inf")

    for _ in range(n_fireflies):
        ind = Values(
            t1=lb.t1 + (ub.t1 - lb.t1) * random.random(),
            t2=lb.t2 + (ub.t2 - lb.t2) * random.random(),
            t3=lb.t3 + (ub.t3 - lb.t3) * random.random(),
        )
        fireflies.append(ind)

        f_val, phi_val = evaluate_spring(ind)
        if phi_val == 0.0 and f_val < best_feasible_f:
            best_feasible_f = f_val
            best_feasible = Values(ind.t1, ind.t2, ind.t3)

    history_f = []
    history_feasible = []
    history_feasible_pct = []
    feasible_last_gen = 0

    for _ in range(t_max):
        alpha = alpha * theta

        for i in range(n_fireflies):
            for j in range(n_fireflies):
                f_i, phi_i = evaluate_spring(fireflies[i])
                f_j, phi_j = evaluate_spring(fireflies[j])

                if is_better(f_i, phi_i, f_j, phi_j, pf):
                    r2 = (
                        (fireflies[i].t1 - fireflies[j].t1) ** 2
                        + (fireflies[i].t2 - fireflies[j].t2) ** 2
                        + (fireflies[i].t3 - fireflies[j].t3) ** 2
                    )
                    beta = beta0 * math.exp(-gamma * r2)

                    fireflies[i].t1 += beta * (fireflies[j].t1 - fireflies[i].t1) + alpha * (random.random() - 0.5) * scale.t1
                    fireflies[i].t2 += beta * (fireflies[j].t2 - fireflies[i].t2) + alpha * (random.random() - 0.5) * scale.t2
                    fireflies[i].t3 += beta * (fireflies[j].t3 - fireflies[i].t3) + alpha * (random.random() - 0.5) * scale.t3

                    fireflies[i].t1 = max(lb.t1, min(ub.t1, fireflies[i].t1))
                    fireflies[i].t2 = max(lb.t2, min(ub.t2, fireflies[i].t2))
                    fireflies[i].t3 = max(lb.t3, min(ub.t3, fireflies[i].t3))

        population = []
        feasible_count = 0

        for ind in fireflies:
            f_val, phi_val = evaluate_spring(ind)
            population.append([Values(ind.t1, ind.t2, ind.t3), f_val, phi_val])

            if phi_val == 0.0:
                feasible_count = feasible_count + 1
                if f_val < best_feasible_f:
                    best_feasible_f = f_val
                    best_feasible = Values(ind.t1, ind.t2, ind.t3)

        feasible_last_gen = feasible_count
        history_feasible_pct.append((feasible_count / n_fireflies) * 100.0)

        population = stochastic_ranking(population, pf)
        for i in range(n_fireflies):
            fireflies[i] = population[i][0]

        history_f.append(population[0][1])
        history_feasible.append(population[0][2] == 0.0)

    if best_feasible is not None:
        final_sol = best_feasible
        final_f, final_phi = evaluate_spring(final_sol)
        is_feasible = True
    else:
        final_sol = Values(fireflies[0].t1, fireflies[0].t2, fireflies[0].t3)
        final_f, final_phi = evaluate_spring(final_sol)
        is_feasible = (final_phi == 0.0)

    return {
        "best_solution": final_sol,
        "best_f": final_f,
        "best_phi": final_phi,
        "is_feasible": is_feasible,
        "feasible_last_gen": feasible_last_gen,
        "history_f": history_f,
        "history_feasible": history_feasible,
        "history_feasible_pct": history_feasible_pct,
    }


def run_firefly_beam(pf: float, seed: int) -> dict:
    """Ejecuta el Algoritmo de Luciérnagas para la Viga usando BeamValues."""
    random.seed(seed)

    n_fireflies = 25
    t_max = 500
    alpha = 1.0
    beta0 = 1.0
    gamma = 0.1
    theta = 0.97

    lb, ub = get_beam_bounds()
    scale = BeamValues(
        x1=abs(ub.x1 - lb.x1),
        x2=abs(ub.x2 - lb.x2),
        x3=abs(ub.x3 - lb.x3),
        x4=abs(ub.x4 - lb.x4),
    )

    fireflies: list[BeamValues] = []
    best_feasible: BeamValues | None = None
    best_feasible_f = float("inf")

    for _ in range(n_fireflies):
        ind = BeamValues(
            x1=lb.x1 + (ub.x1 - lb.x1) * random.random(),
            x2=lb.x2 + (ub.x2 - lb.x2) * random.random(),
            x3=lb.x3 + (ub.x3 - lb.x3) * random.random(),
            x4=lb.x4 + (ub.x4 - lb.x4) * random.random(),
        )
        fireflies.append(ind)

        f_val, phi_val = evaluate_beam(ind)
        if phi_val == 0.0 and f_val < best_feasible_f:
            best_feasible_f = f_val
            best_feasible = BeamValues(ind.x1, ind.x2, ind.x3, ind.x4)

    history_f = []
    history_feasible = []
    history_feasible_pct = []
    feasible_last_gen = 0

    for _ in range(t_max):
        alpha = alpha * theta

        for i in range(n_fireflies):
            for j in range(n_fireflies):
                f_i, phi_i = evaluate_beam(fireflies[i])
                f_j, phi_j = evaluate_beam(fireflies[j])

                if is_better(f_i, phi_i, f_j, phi_j, pf):
                    r2 = (
                        (fireflies[i].x1 - fireflies[j].x1) ** 2
                        + (fireflies[i].x2 - fireflies[j].x2) ** 2
                        + (fireflies[i].x3 - fireflies[j].x3) ** 2
                        + (fireflies[i].x4 - fireflies[j].x4) ** 2
                    )
                    beta = beta0 * math.exp(-gamma * r2)

                    fireflies[i].x1 += beta * (fireflies[j].x1 - fireflies[i].x1) + alpha * (random.random() - 0.5) * scale.x1
                    fireflies[i].x2 += beta * (fireflies[j].x2 - fireflies[i].x2) + alpha * (random.random() - 0.5) * scale.x2
                    fireflies[i].x3 += beta * (fireflies[j].x3 - fireflies[i].x3) + alpha * (random.random() - 0.5) * scale.x3
                    fireflies[i].x4 += beta * (fireflies[j].x4 - fireflies[i].x4) + alpha * (random.random() - 0.5) * scale.x4

                    fireflies[i].x1 = max(lb.x1, min(ub.x1, fireflies[i].x1))
                    fireflies[i].x2 = max(lb.x2, min(ub.x2, fireflies[i].x2))
                    fireflies[i].x3 = max(lb.x3, min(ub.x3, fireflies[i].x3))
                    fireflies[i].x4 = max(lb.x4, min(ub.x4, fireflies[i].x4))

        population = []
        feasible_count = 0

        for ind in fireflies:
            f_val, phi_val = evaluate_beam(ind)
            population.append([BeamValues(ind.x1, ind.x2, ind.x3, ind.x4), f_val, phi_val])

            if phi_val == 0.0:
                feasible_count = feasible_count + 1
                if f_val < best_feasible_f:
                    best_feasible_f = f_val
                    best_feasible = BeamValues(ind.x1, ind.x2, ind.x3, ind.x4)

        feasible_last_gen = feasible_count
        history_feasible_pct.append((feasible_count / n_fireflies) * 100.0)

        population = stochastic_ranking(population, pf)
        for i in range(n_fireflies):
            fireflies[i] = population[i][0]

        history_f.append(population[0][1])
        history_feasible.append(population[0][2] == 0.0)

    if best_feasible is not None:
        final_sol = best_feasible
        final_f, final_phi = evaluate_beam(final_sol)
        is_feasible = True
    else:
        final_sol = BeamValues(fireflies[0].x1, fireflies[0].x2, fireflies[0].x3, fireflies[0].x4)
        final_f, final_phi = evaluate_beam(final_sol)
        is_feasible = (final_phi == 0.0)

    return {
        "best_solution": final_sol,
        "best_f": final_f,
        "best_phi": final_phi,
        "is_feasible": is_feasible,
        "feasible_last_gen": feasible_last_gen,
        "history_f": history_f,
        "history_feasible": history_feasible,
        "history_feasible_pct": history_feasible_pct,
    }