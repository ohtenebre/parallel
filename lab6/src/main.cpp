#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <random>
#include <string>
#include <vector>

constexpr int inf = 1'000'000'000;

int main(int argc, char *argv[])
{
    bool test_mode = false;
    std::string test_path;
    if (argc >= 3 && std::string(argv[1]) == "--test")
    {
        test_mode = true;
        test_path = argv[2];
    }

    MPI_Init(&argc, &argv);
    int proc_num = -1;
    int proc_rank = -1;
    MPI_Comm_size(MPI_COMM_WORLD, &proc_num);
    MPI_Comm_rank(MPI_COMM_WORLD, &proc_rank);

    size_t n = 1000;
    std::vector<int> graph;
    std::vector<int> expected_graph;

    if (test_mode)
    {
        if (proc_rank == 0)
        {
            std::ifstream in(test_path);
            in >> n;

            graph.resize(n * n);
            for (size_t i = 0; i < n * n; ++i)
            {
                int val = 0;
                in >> val;
                graph[i] = (val < 0) ? inf : val;
            }

            expected_graph.resize(n * n);
            for (size_t i = 0; i < n * n; ++i)
            {
                int val = 0;
                in >> val;
                expected_graph[i] = (val < 0) ? inf : val;
            }
        }

        unsigned long long n_ull = static_cast<unsigned long long>(n);
        MPI_Bcast(&n_ull, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        n = static_cast<size_t>(n_ull);
    }
    else if (proc_rank == 0)
    {
        graph.resize(n * n, 0);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<int> disu(1, 100);
        std::bernoulli_distribution disb(0.3);
        for (size_t i = 0; i < n; ++i)
        {
            for (size_t j = 0; j < n; ++j)
            {
                if (i == j)
                    continue;
                if (disb(gen))
                {
                    graph[i * n + j] = inf;
                    continue;
                }
                graph[i * n + j] = disu(gen);
            }
        }
    }

    size_t base = n / static_cast<size_t>(proc_num);
    size_t rem = n % static_cast<size_t>(proc_num);
    size_t my_rows = base + (static_cast<size_t>(proc_rank) < rem ? 1 : 0);

    std::vector<int> local_graph(my_rows * n);

    std::vector<int> sendcounts(proc_num, 0);
    std::vector<int> displs(proc_num, 0);

    if (proc_rank == 0)
    {
        int offset = 0;
        for (int r = 0; r < proc_num; ++r)
        {
            size_t r_rows = base + (static_cast<size_t>(r) < rem ? 1 : 0);
            sendcounts[r] = static_cast<int>(r_rows * n);
            displs[r] = offset;
            offset += sendcounts[r];
        }
    }

    MPI_Scatterv(
        proc_rank == 0 ? graph.data() : nullptr,
        proc_rank == 0 ? sendcounts.data() : nullptr,
        proc_rank == 0 ? displs.data() : nullptr,
        MPI_INT,
        local_graph.data(),
        static_cast<int>(my_rows * n),
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    size_t first_row = base * static_cast<size_t>(proc_rank) + std::min(static_cast<size_t>(proc_rank), rem);
    std::vector<int> k_row(n);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (size_t k = 0; k < n; ++k)
    {
        int my_owner = -1;
        if (k >= first_row and k < first_row + my_rows)
        {
            my_owner = proc_rank;
            for (size_t j = 0; j < n; ++j)
                k_row[j] = local_graph[(k - first_row) * n + j];
        }
        int owner = -1;
        MPI_Allreduce(&my_owner, &owner, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        MPI_Bcast(k_row.data(), static_cast<int>(n), MPI_INT, owner, MPI_COMM_WORLD);
        for (size_t i = 0; i < my_rows; ++i)
        {
            for (size_t j = 0; j < n; ++j)
            {
                if ((local_graph[i * n + k] < inf) and (k_row[j] < inf))
                {
                    auto new_path = local_graph[i * n + k] + k_row[j];
                    if (new_path < local_graph[i * n + j])
                        local_graph[i * n + j] = new_path;
                }
            }
        }
    }

    MPI_Gatherv(
        local_graph.data(),
        static_cast<int>(my_rows * n),
        MPI_INT,
        proc_rank == 0 ? graph.data() : nullptr,
        proc_rank == 0 ? sendcounts.data() : nullptr,
        proc_rank == 0 ? displs.data() : nullptr,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    double end = MPI_Wtime();

    if (proc_rank == 0)
    {
        double duration_ms = (end - start) * 1000.0;

        std::ofstream csv("results.csv", std::ios::app);
        if (csv.is_open())
            csv << proc_num << "," << n << "," << duration_ms << "\n";
    }

    if (test_mode && proc_rank == 0)
    {
        if (graph == expected_graph)
            std::cout << "TEST PASSED\n";
        else
            std::cout << "TEST FAILED\n";
    }

    MPI_Finalize();
    return 0;
}
