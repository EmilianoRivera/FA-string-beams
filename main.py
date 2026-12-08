
import math
import matplotlib.pyplot as plt
from firefly_sr import run_firefly_beam, run_firefly_spring


def calculate_mean(values: list[float]) -> float:
    suma = 0.0
    for v in values:
        suma = suma + v
    return suma / len(values)


def calculate_std(values: list[float], mean_val: float) -> float:
    if len(values) <= 1:
        return 0.0

    suma_cuadrados = 0.0
    for v in values:
        suma_cuadrados = suma_cuadrados + ((v - mean_val) ** 2)

    varianza = suma_cuadrados / (len(values) - 1)
    return math.sqrt(varianza)


def find_median_run(runs: list[dict]) -> dict:
    ordered = list(runs)
    n = len(ordered)

    for _ in range(n):
        for j in range(n - 1):
            r1 = ordered[j]
            r2 = ordered[j + 1]

            if (not r1["is_feasible"]) and r2["is_feasible"]:
                ordered[j], ordered[j + 1] = ordered[j + 1], ordered[j]
            elif r1["is_feasible"] == r2["is_feasible"]:
                if r1["best_f"] > r2["best_f"]:
                    ordered[j], ordered[j + 1] = ordered[j + 1], ordered[j]

    indice_mediana = n // 2
    return ordered[indice_mediana]


def plot_problem_convergence(problem_name: str, median_runs_by_pf: dict):
    """Grafica la convergencia de la corrida mediana y el porcentaje de factibilidad."""
    colores = {0.2: "orange", 0.45: "blue", 0.8: "green"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for pf in [0.2, 0.45, 0.8]:
        run = median_runs_by_pf[pf]
        history_f = run["history_f"]
        history_feasible = run["history_feasible"]
        history_pct = run["history_feasible_pct"]

        generaciones = []
        for g in range(1, len(history_f) + 1):
            generaciones.append(g)

        color = colores[pf]

        ax1.plot(
            generaciones,
            history_f,
            label=f"Pf = {pf} (Mejor líder)",
            color=color,
            linewidth=1.8,
        )

        gen_no_factibles = []
        val_no_factibles = []
        for idx in range(len(generaciones)):
            if not history_feasible[idx]:
                gen_no_factibles.append(generaciones[idx])
                val_no_factibles.append(history_f[idx])

        if len(gen_no_factibles) > 0:
            ax1.scatter(
                gen_no_factibles,
                val_no_factibles,
                color=color,
                marker="x",
                s=28,
                zorder=5,
                label=f"Pf = {pf} (No factible)",
            )

        ax2.plot(
            generaciones,
            history_pct,
            label=f"Pf = {pf}",
            color=color,
            linewidth=1.6,
        )

    ax1.set_title(f"Convergencia (Ejecución Mediana) - Problema: {problem_name}")
    ax1.set_ylabel("Función Objetivo f(x)")
    ax1.grid(True, linestyle=":", alpha=0.7)
    ax1.legend(loc="upper right", fontsize=8, ncol=2)

    ax2.set_title("Porcentaje de Individuos Factibles por Generación")
    ax2.set_xlabel("Generaciones")
    ax2.set_ylabel("Factibilidad (%)")
    ax2.set_ylim(-5, 105)
    ax2.grid(True, linestyle=":", alpha=0.7)
    ax2.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.show()


def main():
    problemas = ["Resorte", "Viga"]
    valores_pf = [0.2, 0.45, 0.8]
    num_corridas = 20

    print("=" * 88)
    print(
        f"{'Problema':<10} | {'Pf':>6} | {'Óptimo (prom)':>15} | "
        f"{'Desv. stand':>14} | {'# Factibles (últ. gen)':>22} | {'Corridas Fact.':>10}"
    )
    print("-" * 88)

    for problema in problemas:
        median_runs_by_pf = {}

        for pf in valores_pf:
            corridas = []

            for i in range(num_corridas):
                semilla = 1000 + i
                if problema == "Resorte":
                    resultado = run_firefly_spring(pf, semilla)
                else:
                    resultado = run_firefly_beam(pf, semilla)
                corridas.append(resultado)

            optimos_factibles = []
            todos_optimos = []
            factibles_ultima_gen = []

            for r in corridas:
                todos_optimos.append(r["best_f"])
                factibles_ultima_gen.append(r["feasible_last_gen"])
                if r["is_feasible"]:
                    optimos_factibles.append(r["best_f"])

            if len(optimos_factibles) > 0:
                datos_metricas = optimos_factibles
            else:
                datos_metricas = todos_optimos

            promedio = calculate_mean(datos_metricas)
            desviacion = calculate_std(datos_metricas, promedio)
            prom_factibles_ult_gen = calculate_mean(factibles_ultima_gen)

            print(
                f"{problema:<10} | {pf:6.2f} | {promedio:15.6f} | "
                f"{desviacion:14.6f} | {prom_factibles_ult_gen:22.2f} | "
                f"{len(optimos_factibles):>6d}/{num_corridas:<3d}"
            )

            median_runs_by_pf[pf] = find_median_run(corridas)

        print("-" * 88)
        plot_problem_convergence(problema, median_runs_by_pf)


if __name__ == "__main__":
    main()
