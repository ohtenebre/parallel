import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results.csv")

plt.figure()

for n_val, group in df.groupby("n"):
    plt.plot(
        group["proc"],
        group["time"],
        label=f"n = {n_val} вершин",
    )

plt.title("Время выполнения алгоритма Флойда — Уоршелла (MPI)")
plt.xlabel("Количество процессов")
plt.ylabel("Время (миллисекунды)")

plt.xticks(sorted(df["proc"].unique()))

plt.legend()
plt.grid(True, linestyle="--", alpha=0.7)

plt.savefig("plot.png", dpi=300, bbox_inches="tight")
plt.show()
