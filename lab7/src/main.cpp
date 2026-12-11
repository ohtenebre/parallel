#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <random>
#include <span>
#include <sys/resource.h>
#include <vector>

constexpr int RUNS = 10;
constexpr double eps = 1e-3;

long get_peak_rss_kb()
{
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0)
        return usage.ru_maxrss;
    return 0;
}

// Ленточный
std::vector<double> dot_lent_mpi(
    std::span<const double> local_a,
    std::span<const double> b,
    size_t my_rows,
    size_t n,
    size_t l,
    int len_k,
    int proc_rank,
    int proc_num,
    const std::vector<int> &recvcounts,
    const std::vector<int> &displs
)
{
    std::vector<double> local_res(my_rows * n, 0.0);
    const size_t step = static_cast<size_t>(std::max(1, len_k));

    for (size_t i_start = 0; i_start < my_rows; i_start += step)
    {
        size_t i_end = std::min(i_start + step, my_rows);
        for (size_t i = i_start; i < i_end; ++i)
        {
            for (size_t k = 0; k < l; ++k)
            {
                double a_ik = local_a[i * l + k];
                for (size_t j = 0; j < n; ++j)
                {
                    local_res[i * n + j] += a_ik * b[k * n + j];
                }
            }
        }
    }

    std::vector<double> global_res;
    if (proc_rank == 0)
        global_res.resize(recvcounts.empty() ? 0 : static_cast<size_t>(displs.back() + recvcounts.back()));

    MPI_Gatherv(
        local_res.data(),
        static_cast<int>(my_rows * n),
        MPI_DOUBLE,
        proc_rank == 0 ? global_res.data() : nullptr,
        proc_rank == 0 ? recvcounts.data() : nullptr,
        proc_rank == 0 ? displs.data() : nullptr,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    return global_res;
}

// Блочный
std::vector<double> dot_block_mpi(
    std::span<const double> local_a,
    std::span<const double> b,
    size_t my_rows,
    size_t n,
    size_t l,
    size_t block_size,
    int proc_rank,
    const std::vector<int> &recvcounts,
    const std::vector<int> &displs
)
{
    std::vector<double> local_res(my_rows * n, 0.0);

    for (size_t i = 0; i < my_rows; i += block_size)
    {
        size_t i_end = std::min(i + block_size, my_rows);
        for (size_t j = 0; j < n; j += block_size)
        {
            size_t j_end = std::min(j + block_size, n);
            for (size_t k = 0; k < l; k += block_size)
            {
                size_t k_end = std::min(k + block_size, l);
                for (size_t ii = i; ii < i_end; ++ii)
                {
                    for (size_t kk = k; kk < k_end; ++kk)
                    {
                        double val = local_a[ii * l + kk];
                        for (size_t jj = j; jj < j_end; ++jj)
                        {
                            local_res[ii * n + jj] += val * b[kk * n + jj];
                        }
                    }
                }
            }
        }
    }

    std::vector<double> global_res;
    if (proc_rank == 0)
        global_res.resize(recvcounts.empty() ? 0 : static_cast<size_t>(displs.back() + recvcounts.back()));

    MPI_Gatherv(
        local_res.data(),
        static_cast<int>(my_rows * n),
        MPI_DOUBLE,
        proc_rank == 0 ? global_res.data() : nullptr,
        proc_rank == 0 ? recvcounts.data() : nullptr,
        proc_rank == 0 ? displs.data() : nullptr,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    return global_res;
}

bool check_equality(std::span<const double> v1, std::span<const double> v2)
{
    if (v1.size() != v2.size())
        return false;

    for (size_t i = 0; i < v1.size(); ++i)
    {
        if (std::abs(v1[i] - v2[i]) > eps)
        {
            std::cerr << "Mismatch at index " << i << ": " << v1[i] << " != " << v2[i] << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int proc_num = 1;
    int proc_rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &proc_num);
    MPI_Comm_rank(MPI_COMM_WORLD, &proc_rank);

    size_t m = 1500;
    size_t l = 1500;
    size_t n = 1500;
    int len_k = 128;
    size_t block_size = 64;

    std::vector<double> a;
    std::vector<double> b(l * n, 0.0);

    if (proc_rank == 0)
    {
        a.resize(m * l, 0.0);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(-10.0f, 10.0f);

        for (size_t i = 0; i < m * l; ++i)
            a[i] = static_cast<double>(dis(gen));
        for (size_t i = 0; i < l * n; ++i)
            b[i] = static_cast<double>(dis(gen));
    }

    MPI_Bcast(b.data(), static_cast<int>(l * n), MPI_DOUBLE, 0, MPI_COMM_WORLD);

    size_t base = m / static_cast<size_t>(proc_num);
    size_t rem = m % static_cast<size_t>(proc_num);
    size_t my_rows = base + (static_cast<size_t>(proc_rank) < rem ? 1 : 0);

    std::vector<int> sendcounts(proc_num, 0);
    std::vector<int> displs(proc_num, 0);
    std::vector<int> recvcounts_c(proc_num, 0);
    std::vector<int> displs_c(proc_num, 0);

    if (proc_rank == 0)
    {
        int off_a = 0;
        int off_c = 0;
        for (int r = 0; r < proc_num; ++r)
        {
            size_t r_rows = base + (static_cast<size_t>(r) < rem ? 1 : 0);
            sendcounts[r] = static_cast<int>(r_rows * l);
            displs[r] = off_a;
            off_a += sendcounts[r];

            recvcounts_c[r] = static_cast<int>(r_rows * n);
            displs_c[r] = off_c;
            off_c += recvcounts_c[r];
        }
    }

    std::vector<double> local_a(my_rows * l, 0.0);
    MPI_Scatterv(
        proc_rank == 0 ? a.data() : nullptr,
        proc_rank == 0 ? sendcounts.data() : nullptr,
        proc_rank == 0 ? displs.data() : nullptr,
        MPI_DOUBLE,
        local_a.data(),
        static_cast<int>(my_rows * l),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    double log_time_sum_lent = 0.0;
    double log_time_sum_block = 0.0;
    bool ok = true;

    for (int run = 0; run < RUNS; ++run)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        auto res_lent = dot_lent_mpi(
            local_a, b, my_rows, n, l, len_k, proc_rank, proc_num, recvcounts_c, displs_c
        );
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();

        MPI_Barrier(MPI_COMM_WORLD);
        double t2 = MPI_Wtime();
        auto res_block = dot_block_mpi(
            local_a, b, my_rows, n, l, block_size, proc_rank, recvcounts_c, displs_c
        );
        MPI_Barrier(MPI_COMM_WORLD);
        double t3 = MPI_Wtime();

        if (proc_rank == 0)
        {
            double us_lent = (t1 - t0) * 1e6;
            double us_block = (t3 - t2) * 1e6;
            log_time_sum_lent += std::log(std::max(us_lent, 1.0));
            log_time_sum_block += std::log(std::max(us_block, 1.0));

            if (!check_equality(res_lent, res_block))
            {
                ok = false;
                break;
            }
        }
    }

    long local_rss_kb = get_peak_rss_kb();
    long max_rss_kb = 0;
    MPI_Reduce(&local_rss_kb, &max_rss_kb, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    long sum_rss_kb = 0;
    MPI_Reduce(&local_rss_kb, &sum_rss_kb, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (proc_rank == 0 && ok)
    {
        double mean_lent = std::exp(log_time_sum_lent / RUNS);
        double mean_block = std::exp(log_time_sum_block / RUNS);

        std::ofstream out("bin/stat_mpi.csv", std::ios::app);
        out.seekp(0, std::ios::end);
        if (out.tellp() == 0)
            out << "Procs,Time_lent_us,Time_block_us,Max_RSS_KB,Sum_RSS_KB\n";

        out << proc_num << "," << mean_lent << "," << mean_block << "," << max_rss_kb << "," << sum_rss_kb << "\n";
        std::cout << "Procs=" << proc_num
                  << " lent=" << mean_lent << " us"
                  << " block=" << mean_block << " us"
                  << " max_rss=" << max_rss_kb << " KB"
                  << " sum_rss=" << sum_rss_kb << " KB\n";
    }

    MPI_Finalize();
    return ok ? 0 : 1;
}
