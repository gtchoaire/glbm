#ifndef BUDGET_STATISTICS_H
#define BUDGET_STATISTICS_H

// Host-side time averages for the turbulent kinetic energy budget.
//
// The solver moments are copied to h_moments at each sample and averaged on
// the CPU in double precision, because the full-volume accumulators do not fit
// in GPU memory for the largest cases. Averaging runs on a background thread
// while the GPUs advance; wait() must be called before h_moments is reused.

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <thread>
#include <vector>

#include "globalStructs.cuh"

constexpr int NUM_BUDGET_FIELDS = 26;

// The first 16 fields match local_fields.bin. drho = rho - rho_0, so that
// p' = cs2 drho'.
enum BudgetFieldIndex
{
    BUDGET_UX = 0,
    BUDGET_UY,
    BUDGET_UZ,
    BUDGET_SXX,
    BUDGET_SXY,
    BUDGET_SXZ,
    BUDGET_SYY,
    BUDGET_SYZ,
    BUDGET_SZZ,
    BUDGET_UX2,
    BUDGET_UY2,
    BUDGET_UZ2,
    BUDGET_UXUY,
    BUDGET_UXUZ,
    BUDGET_UYUZ,
    BUDGET_S2,
    BUDGET_DRHO,
    BUDGET_UX_DRHO,
    BUDGET_UY_DRHO,
    BUDGET_UZ_DRHO,
    BUDGET_UX_UU, // u_x u_b u_b
    BUDGET_UY_UU,
    BUDGET_UZ_UU,
    BUDGET_US_X, // u_b S_xb
    BUDGET_US_Y,
    BUDGET_US_Z
};

struct BudgetStatistics
{
    // [field][z][y][x] over the global domain, x fastest.
    std::vector<double> means;
    std::size_t samples = 0;
    std::size_t start_step = 0;
    std::size_t end_step = 0;
    std::size_t sample_interval = 1;
    // h_moments of each subdomain, pinned while registered.
    std::vector<dfloat *> host_moments;
    std::thread worker;
    // Wall time spent copying (solver stalled) and averaging (overlapped).
    double copy_seconds = 0.0;
    double average_seconds = 0.0;
    double wait_seconds = 0.0;
};

std::size_t budgetGlobalNodes();

std::filesystem::path budgetStatisticsPath(
    const std::filesystem::path &statistics_directory);

void allocateBudgetStatistics(
    BudgetStatistics &statistics,
    std::size_t start_step,
    std::size_t end_step,
    std::size_t sample_interval);

// Pins the host moment buffer of each subdomain, shared by its two states, so
// that the device-to-host copies run at full bandwidth.
void pinBudgetHostMoments(
    BudgetStatistics &statistics, const std::vector<dfloat *> &host_moments);

// Copies the moments of every subdomain into its host buffer and starts the
// averaging thread. streams[i] must contain the completed step of states[i].
void sampleBudgetStatistics(
    BudgetStatistics &statistics,
    const std::vector<LBMState *> &states,
    const std::vector<int> &devices,
    const std::vector<cudaStream_t> &streams);

void waitBudgetStatistics(BudgetStatistics &statistics);

// Averages the moments already in the host buffers, synchronously.
void accumulateBudgetFromHost(BudgetStatistics &statistics, unsigned int threads);

std::filesystem::path writeBudgetStatistics(
    BudgetStatistics &statistics,
    std::size_t step,
    const std::filesystem::path &statistics_directory);

void readBudgetStatistics(
    BudgetStatistics &statistics,
    std::size_t expected_step,
    const std::filesystem::path &statistics_directory);

void freeBudgetStatistics(BudgetStatistics &statistics);

#endif
