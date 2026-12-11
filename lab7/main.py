import matplotlib.pyplot as plt
import pandas as pd

# 1. Загрузка данных
# Ожидаем, что в OpenMP CSV колонки: Threads,Time_lent,Time_blocks (и опционально Max_RSS_KB)
df_omp = pd.read_csv("bin/stat.csv")
df_mpi = pd.read_csv("bin/stat_mpi.csv")

# Оставляем только точки из задания: 1, 2, 4, 8
target_workers = [1, 2, 4, 8]
df_omp = df_omp[df_omp["Threads"].isin(target_workers)].sort_values("Threads")
df_mpi = df_mpi[df_mpi["Procs"].isin(target_workers)].sort_values("Procs")

# --- ГРАФИК 1: Сравнение времени выполнения (OpenMP vs MPI) ---
plt.figure(figsize=(8, 5))

plt.plot(df_omp["Threads"], df_omp["Time_lent"], marker="o", label="OpenMP — Lent (Linear)")
plt.plot(df_omp["Threads"], df_omp["Time_blocks"], marker="o", label="OpenMP — Block (Tiling)")
plt.plot(df_mpi["Procs"], df_mpi["Time_lent_us"], marker="s", linestyle="--", label="MPI — Lent (Linear)")
plt.plot(df_mpi["Procs"], df_mpi["Time_block_us"], marker="s", linestyle="--", label="MPI — Block (Tiling)")

plt.xlabel("Количество потоков / процессов")
plt.ylabel("Время (микросекунды)")
plt.xticks(target_workers)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend()
plt.savefig("time_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

# --- ГРАФИК 2: Отдельно сравнение Block (чтобы мелкие значения не сливались) ---
plt.figure(figsize=(8, 5))

plt.plot(df_omp["Threads"], df_omp["Time_blocks"], marker="o", color="tab:orange", label="OpenMP — Block")
plt.plot(df_mpi["Procs"], df_mpi["Time_block_us"], marker="s", linestyle="--", color="tab:red", label="MPI — Block")

plt.xlabel("Количество потоков / процессов")
plt.ylabel("Время (микросекунды)")
plt.xticks(target_workers)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend()
plt.savefig("block_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

if "Max_RSS_KB" in df_omp.columns:
    merged = pd.merge(
        df_mpi[["Procs", "Max_RSS_KB", "Sum_RSS_KB"]],
        df_omp[["Threads", "Max_RSS_KB"]],
        left_on="Procs",
        right_on="Threads",
        suffixes=("_MPI", "_OMP"),
    )

    merged["OMP_vs_MPI_Sum_%"] = (merged["Max_RSS_KB_OMP"] / merged["Sum_RSS_KB"]) * 100.0
    merged["OMP_vs_MPI_Max_%"] = (merged["Max_RSS_KB_OMP"] / merged["Max_RSS_KB_MPI"]) * 100.0

    print("\n--- Сводная таблица по памяти ---")
    print(merged.to_string(index=False))

    plt.figure(figsize=(8, 5))
    x = range(len(merged))
    width = 0.25

    plt.bar([i - width for i in x], merged["Sum_RSS_KB"] / 1024, width=width, label="MPI (Сумма по процессам, МБ)")
    plt.bar([i for i in x], merged["Max_RSS_KB_MPI"] / 1024, width=width, label="MPI (Макс. на 1 процесс, МБ)")
    plt.bar([i + width for i in x], merged["Max_RSS_KB_OMP"] / 1024, width=width, label="OpenMP (Общий процесс, МБ)")

    plt.xlabel("Количество потоков / процессов")
    plt.ylabel("Пиковая память RSS (МБ)")
    plt.xticks(list(x), merged["Procs"])
    plt.grid(True, axis="y", linestyle="--", alpha=0.7)
    plt.legend()
    plt.savefig("memory_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()