import random
import math
import matplotlib.pyplot as plt
from dataclasses import dataclass


@dataclass
class Values:
    t1: float
    t2: float
    t3: float


###################################################################
# Problema del Diseño del Resorte (Tensión/Compresión)
###################################################################

def boundariesCons(v: Values, verbose: bool = False) -> bool:
    estado = 0

    BIT_T1 = 1
    BIT_T2 = 2
    BIT_T3 = 4

    if 0.05 <= v.t1 <= 2.0:
        if verbose:
            print("T1 está dentro del rango")
        estado |= BIT_T1

    if 0.25 <= v.t2 <= 1.30:
        if verbose:
            print("T2 está dentro del rango")
        estado |= BIT_T2

    if 2.0 <= v.t3 <= 15.0:
        if verbose:
            print("T3 está dentro del rango")
        estado |= BIT_T3

    if estado == 7:
        if verbose:
            print("Todas las cotas se cumplieron")
        return True

    return False


def springObjectiveFunction(v: Values) -> float:
    return (v.t3 + 2.0) * v.t2 * (v.t1 ** 2)


# Funciones de restricción expresadas en forma estándar g(v) <= 0

def penaltyFunctionT1(v: Values, verbose: bool = False) -> float:
    if boundariesCons(v, verbose):
        numerator = (v.t2 ** 2) * v.t3
        denominator = 71785.0 * (v.t1 ** 4)
        div = 1.0 - (numerator / denominator)
        if verbose and div <= 0:
            print(f"Satisface restricción de desigualdad 1: {div}")
        return div
    else:
        if verbose:
            print("Ingresa valores dentro de los intervalos correctos:", v)
        return float('inf')


def penaltyFunctionT2(v: Values, verbose: bool = False) -> float:
    if boundariesCons(v, verbose):
        numerator1 = 4.0 * (v.t2 ** 2) - (v.t1 * v.t2)
        denominator1 = 12566.0 * (v.t2 * (v.t1 ** 3) - (v.t1 ** 4))
        denominator2 = 5108.0 * (v.t1 ** 2)

        div = (numerator1 / denominator1) + (1.0 / denominator2) - 1.0
        if verbose and div <= 0:
            print(f"Satisface restricción de desigualdad 2: {div}")
        return div
    else:
        if verbose:
            print("Ingresa valores dentro de los intervalos correctos:", v)
        return float('inf')


def penaltyFunctionT3(v: Values, verbose: bool = False) -> float:
    if boundariesCons(v, verbose):
        denominator = (v.t2 ** 2) * v.t3
        div = 1.0 - (140.45 * v.t1 / denominator)
        if verbose and div <= 0:
            print(f"Satisface restricción de desigualdad 3: {div}")
        return div
    else:
        if verbose:
            print("Ingresa valores dentro de los intervalos correctos:", v)
        return float('inf')


def penaltyFunctionT4(v: Values, verbose: bool = False) -> float:
    if boundariesCons(v, verbose):
        div = ((v.t1 + v.t2) / 1.5) - 1.0
        if verbose and div <= 0:
            print(f"Satisface restricción de desigualdad 4: {div}")
        return div
    else:
        if verbose:
            print("Ingresa valores dentro de los intervalos correctos:", v)
        return float('inf')


def evaluateIndividual(v: Values) -> tuple[float, float]:
    """
    Retorna (f, phi):
      - f: peso real del resorte (función objetivo).
      - phi: suma total de violaciones de restricciones (0.0 si todas se cumplen).
    """
    f = springObjectiveFunction(v)

    g1 = penaltyFunctionT1(v)
    g2 = penaltyFunctionT2(v)
    g3 = penaltyFunctionT3(v)
    g4 = penaltyFunctionT4(v)

    phi = max(0.0, g1) + max(0.0, g2) + max(0.0, g3) + max(0.0, g4)
    return f, phi


###################################################################
# Jerarquía Estocástica (Stochastic Ranking)
###################################################################

def isBetter(f_i: float, phi_i: float, f_j: float, phi_j: float, Pf: float = 0.45) -> bool:
    """Determina si el individuo j es mejor que i bajo jerarquía estocástica."""
    if (phi_i == 0.0 and phi_j == 0.0) or (random.random() < Pf):
        return f_j < f_i
    else:
        return phi_j < phi_i


def stochasticRanking(
    population: list[tuple[Values, float, float]],
    Pf: float = 0.45
) -> list[tuple[Values, float, float]]:
    """Ordena la población mediante ordenamiento de burbuja con jerarquía estocástica."""
    N = len(population)
    for _ in range(N):
        swapped = False
        for j in range(N - 1):
            _, f_j, phi_j = population[j]
            _, f_next, phi_next = population[j + 1]

            if (phi_j == 0.0 and phi_next == 0.0) or (random.random() < Pf):
                if f_j > f_next:
                    population[j], population[j + 1] = population[j + 1], population[j]
                    swapped = True
            else:
                if phi_j > phi_next:
                    population[j], population[j + 1] = population[j + 1], population[j]
                    swapped = True

        if not swapped:
            break

    return population


###################################################################
# Algoritmo de Luciérnagas (FA)
###################################################################

def ra() -> float:
    return random.random()


def FA() -> tuple[list[float], list[float]]:
    n = 20
    alpha = 1.0
    beta0 = 1.0
    gamma = 0.1
    theta = 0.97
    tMax = 500
    Pf = 0.45

    Lb = Values(0.05, 0.25, 2.0)
    Ub = Values(2.0, 1.30, 15.0)

    ns: list[Values] = []
    fitness_data: list[tuple[float, float]] = []

    best_feasible: Values | None = None
    best_feasible_f = float('inf')

    # 1. Inicialización
    for _ in range(n):
        firefly = Values(
            t1=Lb.t1 + (Ub.t1 - Lb.t1) * ra(),
            t2=Lb.t2 + (Ub.t2 - Lb.t2) * ra(),
            t3=Lb.t3 + (Ub.t3 - Lb.t3) * ra()
        )
        f_val, phi_val = evaluateIndividual(firefly)
        ns.append(firefly)
        fitness_data.append((f_val, phi_val))

        if phi_val == 0.0 and f_val < best_feasible_f:
            best_feasible_f = f_val
            best_feasible = Values(firefly.t1, firefly.t2, firefly.t3)

    scale = Values(
        t1=abs(Ub.t1 - Lb.t1),
        t2=abs(Ub.t2 - Lb.t2),
        t3=abs(Ub.t3 - Lb.t3)
    )

    historial_f: list[float] = []
    historial_phi: list[float] = []

    # 2. Ciclo principal de generaciones
    for k in range(tMax):
        alpha = alpha * theta

        for i in range(n):
            for j in range(n):
                f_i, phi_i = evaluateIndividual(ns[i])
                f_j, phi_j = evaluateIndividual(ns[j])

                if isBetter(f_i, phi_i, f_j, phi_j, Pf):
                    r2 = (
                        (ns[i].t1 - ns[j].t1) ** 2 +
                        (ns[i].t2 - ns[j].t2) ** 2 +
                        (ns[i].t3 - ns[j].t3) ** 2
                    )
                    beta = beta0 * math.exp(-gamma * r2)

                    ns[i].t1 += beta * (ns[j].t1 - ns[i].t1) + alpha * (ra() - 0.5) * scale.t1
                    ns[i].t2 += beta * (ns[j].t2 - ns[i].t2) + alpha * (ra() - 0.5) * scale.t2
                    ns[i].t3 += beta * (ns[j].t3 - ns[i].t3) + alpha * (ra() - 0.5) * scale.t3

                    # Mantener dentro de cotas
                    ns[i].t1 = max(Lb.t1, min(Ub.t1, ns[i].t1))
                    ns[i].t2 = max(Lb.t2, min(Ub.t2, ns[i].t2))
                    ns[i].t3 = max(Lb.t3, min(Ub.t3, ns[i].t3))

        # 3. Reevaluación y ordenamiento con Jerarquía Estocástica
        population: list[tuple[Values, float, float]] = []
        for ind in ns:
            f_val, phi_val = evaluateIndividual(ind)
            population.append((ind, f_val, phi_val))

            if phi_val == 0.0 and f_val < best_feasible_f:
                best_feasible_f = f_val
                best_feasible = Values(ind.t1, ind.t2, ind.t3)

        population = stochasticRanking(population, Pf=Pf)

        for i in range(n):
            ns[i] = population[i][0]
            fitness_data[i] = (population[i][1], population[i][2])

        f_top, phi_top = fitness_data[0]
        nbest = Values(ns[0].t1, ns[0].t2, ns[0].t3)

        # Registramos el mejor factible histórico si existe; si aún no hay factibles, el líder actual
        if best_feasible is not None:
            historial_f.append(best_feasible_f)
            historial_phi.append(0.0)
        else:
            historial_f.append(f_top)
            historial_phi.append(phi_top)

        if (k + 1) % 50 == 0 or k == 0:
            print(f"Generación: {k + 1:3d} | Líder f(x): {f_top:.6f} | Violación phi(x): {phi_top:.6f} | Punto: {nbest}")

    # 4. Reporte final
    final_solution = best_feasible if best_feasible is not None else Values(ns[0].t1, ns[0].t2, ns[0].t3)
    final_f, final_phi = evaluateIndividual(final_solution)

    print("\n===================================================")
    print("RESULTADO FINAL (JERARQUÍA ESTOCÁSTICA)")
    print("===================================================")
    print(f"Peso del resorte f(x): {final_f:.6f}")
    print(f"Violación total phi(x): {final_phi:.6f}")
    print(f"Mejor punto: t1={final_solution.t1:.6f}, t2={final_solution.t2:.6f}, t3={final_solution.t3:.6f}")
    print("Verificación de restricciones del mejor punto:")
    print(f"  g1 = {penaltyFunctionT1(final_solution):.6f}")
    print(f"  g2 = {penaltyFunctionT2(final_solution):.6f}")
    print(f"  g3 = {penaltyFunctionT3(final_solution):.6f}")
    print(f"  g4 = {penaltyFunctionT4(final_solution):.6f}")

    return historial_f, historial_phi


###################################################################
# Gráfica de Convergencia
###################################################################

def plotConvergence(historial_f: list[float], historial_phi: list[float]):
    tMax = len(historial_f)
    generaciones = range(1, tMax + 1)

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(generaciones, historial_f, label="Mejor Función Objetivo f(x)", color="blue", linewidth=2)
    ax1.set_xlabel("Generaciones (Iteraciones)")
    ax1.set_ylabel("Peso del Resorte f(x)", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")
    ax1.grid(True, linestyle=":", alpha=0.7)

    ax2 = ax1.twinx()
    ax2.plot(generaciones, historial_phi, label="Violación de Restricciones phi(x)", color="red", linestyle="--", linewidth=1.5)
    ax2.set_ylabel("Suma de Violaciones phi(x)", color="red")
    ax2.tick_params(axis="y", labelcolor="red")

    plt.title("Convergencia - FA con Jerarquía Estocástica (Diseño de Resorte)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    hist_f, hist_phi = FA()
    plotConvergence(hist_f, hist_phi)