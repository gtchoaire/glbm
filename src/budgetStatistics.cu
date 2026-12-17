#include "../include/budgetStatistics.h"

#include <algorithm>
#include <array>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "../include/definitions.h"
#include "../include/globalFunctions.cuh"
#include PROPERTIES

namespace
{
constexpr int FORMAT_VERSION = 1;
constexpr std::array<const char *, NUM_BUDGET_FIELDS> FIELD_NAMES{
    "ux_mean", "uy_mean", "uz_mean",
    "Sxx_mean", "Sxy_mean", "Sxz_mean", "Syy_mean", "Syz_mean", "Szz_mean",
    "ux2_mean", "uy2_mean", "uz2_mean", "uxuy_mean", "uxuz_mean", "uyuz_mean",
    "S2_mean",
    "drho_mean", "ux_drho_mean", "uy_drho_mean", "uz_drho_mean",
    "ux_uu_mean", "uy_uu_mean", "uz_uu_mean",
    "uS_x_mean", "uS_y_mean", "uS_z_mean"};

void require(const bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error("Budget statistics: " + message);
}

std::string readLine(std::ifstream &input)
{
    std::string line;
    require(static_cast<bool>(std::getline(input, line)), "incomplete header");
    return line;
}

template <typename... Values>
void parseLine(const std::string &line, const char *expected_key, Values &...values)
{
    std::istringstream parser(line);
    std::string key;
    parser >> key;
    require(key == expected_key, "expected header field '" + std::string(expected_key) + "'");
    require(static_cast<bool>((parser >> ... >> values)), "invalid value for '" + std::string(expected_key) + "'");
    parser >> std::ws;
    require(parser.eof(), "extra value in '" + std::string(expected_key) + "'");
}

constexpr std::size_t scalarIndex(const int x, const int y, const int z)
{
    return idxScalarBlock(
        x % BLOCK_NX, y % BLOCK_NY, z % BLOCK_NZ,
        x / BLOCK_NX, y / BLOCK_NY, z / BLOCK_NZ);
}

// Same quantities as evaluateLocalFields, from the post-collision moments.
inline void evaluateBudgetFields(const dfloat *moments, const std::size_t index, double *values)
{
    const auto moment = [moments, index](const int m)
    { return static_cast<double>(moments[LBMState::storageIndex(m, index)]); };

    const double ux = moment(M_UX_INDEX) / static_cast<double>(F_M_I_SCALE);
    const double uy = moment(M_UY_INDEX) / static_cast<double>(F_M_I_SCALE);
    const double uz = moment(M_UZ_INDEX) / static_cast<double>(F_M_I_SCALE);
    const double mxx = moment(M_MXX_INDEX) / static_cast<double>(F_M_II_SCALE);
    const double mxy = moment(M_MXY_INDEX) / static_cast<double>(F_M_IJ_SCALE);
    const double mxz = moment(M_MXZ_INDEX) / static_cast<double>(F_M_IJ_SCALE);
    const double myy = moment(M_MYY_INDEX) / static_cast<double>(F_M_II_SCALE);
    const double myz = moment(M_MYZ_INDEX) / static_cast<double>(F_M_IJ_SCALE);
    const double mzz = moment(M_MZZ_INDEX) / static_cast<double>(F_M_II_SCALE);
    const double drho = moment(M_RHO_INDEX);

    const double factor = 0.5 * static_cast<double>(as2) *
                          static_cast<double>(OMEGA) / static_cast<double>(T_OMEGA);

    const double Sxx = factor * (ux * ux - mxx);
    const double Sxy = factor * (ux * uy - mxy);
    const double Sxz = factor * (ux * uz - mxz);
    const double Syy = factor * (uy * uy - myy);
    const double Syz = factor * (uy * uz - myz);
    const double Szz = factor * (uz * uz - mzz);
    const double uu = ux * ux + uy * uy + uz * uz;

    values[BUDGET_UX] = ux;
    values[BUDGET_UY] = uy;
    values[BUDGET_UZ] = uz;
    values[BUDGET_SXX] = Sxx;
    values[BUDGET_SXY] = Sxy;
    values[BUDGET_SXZ] = Sxz;
    values[BUDGET_SYY] = Syy;
    values[BUDGET_SYZ] = Syz;
    values[BUDGET_SZZ] = Szz;
    values[BUDGET_UX2] = ux * ux;
    values[BUDGET_UY2] = uy * uy;
    values[BUDGET_UZ2] = uz * uz;
    values[BUDGET_UXUY] = ux * uy;
    values[BUDGET_UXUZ] = ux * uz;
    values[BUDGET_UYUZ] = uy * uz;
    values[BUDGET_S2] = Sxx * Sxx + Syy * Syy + Szz * Szz +
                        2.0 * (Sxy * Sxy + Sxz * Sxz + Syz * Syz);
    values[BUDGET_DRHO] = drho;
    values[BUDGET_UX_DRHO] = ux * drho;
    values[BUDGET_UY_DRHO] = uy * drho;
    values[BUDGET_UZ_DRHO] = uz * drho;
    values[BUDGET_UX_UU] = ux * uu;
    values[BUDGET_UY_UU] = uy * uu;
    values[BUDGET_UZ_UU] = uz * uu;
    values[BUDGET_US_X] = ux * Sxx + uy * Sxy + uz * Sxz;
    values[BUDGET_US_Y] = ux * Sxy + uy * Syy + uz * Syz;
    values[BUDGET_US_Z] = ux * Sxz + uy * Syz + uz * Szz;
}

// Running mean over the global planes [z_begin, z_end).
void accumulatePlanes(
    std::vector<double> &means,
    const std::vector<dfloat *> &host_moments,
    const double inverse_samples,
    const int z_begin,
    const int z_end)
{
    const std::size_t nodes = budgetGlobalNodes();
    double values[NUM_BUDGET_FIELDS];
    for (int z = z_begin; z < z_end; ++z)
    {
        const dfloat *moments = host_moments[z / NZ];
        const int local_z = z % NZ;
        for (int y = 0; y < NY; ++y)
            for (int x = 0; x < NX; ++x)
            {
                evaluateBudgetFields(moments, scalarIndex(x, y, local_z), values);
                const std::size_t node =
                    static_cast<std::size_t>(x) + GLOBAL_NX * (static_cast<std::size_t>(y) + GLOBAL_NY * static_cast<std::size_t>(z));
                for (int field = 0; field < NUM_BUDGET_FIELDS; ++field)
                {
                    double &mean = means[field * nodes + node];
                    mean += (values[field] - mean) * inverse_samples;
                }
            }
    }
}

double secondsSince(const std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void accumulate(BudgetStatistics &statistics, const unsigned int requested_threads)
{
    const auto start = std::chrono::steady_clock::now();
    const unsigned int threads = std::max(1u, std::min<unsigned int>(requested_threads, GLOBAL_NZ));
    const double inverse_samples = 1.0 / static_cast<double>(statistics.samples + 1);
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned int t = 0; t < threads; ++t)
    {
        const int z_begin = static_cast<int>(static_cast<std::size_t>(GLOBAL_NZ) * t / threads);
        const int z_end = static_cast<int>(static_cast<std::size_t>(GLOBAL_NZ) * (t + 1) / threads);
        pool.emplace_back(accumulatePlanes, std::ref(statistics.means),
                          std::cref(statistics.host_moments), inverse_samples, z_begin, z_end);
    }
    for (std::thread &thread : pool)
        thread.join();
    ++statistics.samples;
    statistics.average_seconds += secondsSince(start);
}

// Leaves cores for the thread that launches the solver kernels.
unsigned int workerThreads()
{
    const unsigned int available = std::thread::hardware_concurrency();
    return available > 4 ? available - 4 : 1;
}
} // namespace

std::size_t budgetGlobalNodes()
{
    return static_cast<std::size_t>(GLOBAL_NX) * GLOBAL_NY * GLOBAL_NZ;
}

std::filesystem::path budgetStatisticsPath(const std::filesystem::path &statistics_directory)
{
    return statistics_directory / "budget_fields.bin";
}

void allocateBudgetStatistics(
    BudgetStatistics &statistics,
    const std::size_t start_step,
    const std::size_t end_step,
    const std::size_t sample_interval)
{
    require(sample_interval > 0, "sample interval must be positive");
    require(end_step > start_step, "invalid sampling window");
    statistics.means.assign(static_cast<std::size_t>(NUM_BUDGET_FIELDS) * budgetGlobalNodes(), 0.0);
    statistics.samples = 0;
    statistics.start_step = start_step;
    statistics.end_step = end_step;
    statistics.sample_interval = sample_interval;
}

void pinBudgetHostMoments(BudgetStatistics &statistics, const std::vector<dfloat *> &host_moments)
{
    require(statistics.host_moments.empty(), "host moments already registered");
    require(host_moments.size() == static_cast<std::size_t>(NUM_GPUS), "one host buffer per subdomain is required");
    for (dfloat *buffer : host_moments)
    {
        require(buffer != nullptr, "host moments are not allocated");
        checkCuda(cudaHostRegister(buffer, MEM_SIZE_MOM, cudaHostRegisterPortable));
    }
    statistics.host_moments = host_moments;
}

void waitBudgetStatistics(BudgetStatistics &statistics)
{
    if (statistics.worker.joinable())
        statistics.worker.join();
}

void sampleBudgetStatistics(
    BudgetStatistics &statistics,
    const std::vector<LBMState *> &states,
    const std::vector<int> &devices,
    const std::vector<cudaStream_t> &streams)
{
    require(statistics.host_moments.size() == states.size(), "host moments are not registered");
    const auto wait_start = std::chrono::steady_clock::now();
    waitBudgetStatistics(statistics);
    statistics.wait_seconds += secondsSince(wait_start);

    // Let the queued steps finish first, so that copy_seconds is the transfer.
    for (std::size_t gpu = 0; gpu < states.size(); ++gpu)
    {
        checkCuda(cudaSetDevice(devices[gpu]));
        checkCuda(cudaStreamSynchronize(streams[gpu]));
    }

    const auto copy_start = std::chrono::steady_clock::now();
    for (std::size_t gpu = 0; gpu < states.size(); ++gpu)
    {
        checkCuda(cudaSetDevice(devices[gpu]));
        checkCuda(cudaMemcpyAsync(statistics.host_moments[gpu], states[gpu]->d_moments,
                                  MEM_SIZE_MOM, cudaMemcpyDeviceToHost, streams[gpu]));
    }
    for (std::size_t gpu = 0; gpu < states.size(); ++gpu)
    {
        checkCuda(cudaSetDevice(devices[gpu]));
        checkCuda(cudaStreamSynchronize(streams[gpu]));
    }
    statistics.copy_seconds += secondsSince(copy_start);

    statistics.worker = std::thread(accumulate, std::ref(statistics), workerThreads());
}

void accumulateBudgetFromHost(BudgetStatistics &statistics, const unsigned int threads)
{
    require(statistics.host_moments.size() == static_cast<std::size_t>(NUM_GPUS), "host moments are not set");
    waitBudgetStatistics(statistics);
    accumulate(statistics, threads);
}

std::filesystem::path writeBudgetStatistics(
    BudgetStatistics &statistics,
    const std::size_t step,
    const std::filesystem::path &statistics_directory)
{
    waitBudgetStatistics(statistics);
    require(statistics.samples > 0, "cannot write zero samples");
    require(step > statistics.start_step, "statistics precede the sampling window");
    const std::size_t last_step = std::min(step, statistics.end_step);
    require(statistics.samples == (last_step - statistics.start_step) / statistics.sample_interval,
            "sample count does not match the simulation step");

    std::filesystem::create_directories(statistics_directory);
    const std::filesystem::path target = budgetStatisticsPath(statistics_directory);
    std::ofstream output(target.string() + ".tmp", std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(output), "cannot open temporary output file");

    output << "GLBM_BUDGET_STATISTICS " << FORMAT_VERSION << '\n'
           << "dimensions " << GLOBAL_NX << ' ' << GLOBAL_NY << ' ' << GLOBAL_NZ << '\n'
           << std::setprecision(std::numeric_limits<dfloat>::max_digits10)
           << "reynolds " << RE << '\n'
           << "u_max " << U_MAX << '\n'
           << "aspect_ratio " << SAR << '\n'
           << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "omega " << static_cast<double>(OMEGA) << '\n'
           << "step " << step << '\n'
           << "start_step " << statistics.start_step << '\n'
           << "end_step " << statistics.end_step << '\n'
           << "sample_interval " << statistics.sample_interval << '\n'
           << "samples " << statistics.samples << '\n'
           << "fields " << NUM_BUDGET_FIELDS << '\n'
           << "field_names";
    for (const char *name : FIELD_NAMES)
        output << ' ' << name;
    output << "\nprecision float64\nlayout field_major_zyx\ndata\n";
    output.write(reinterpret_cast<const char *>(statistics.means.data()),
                 static_cast<std::streamsize>(statistics.means.size() * sizeof(double)));
    output.close();
    require(static_cast<bool>(output), "failed while writing data");
    return target;
}

void readBudgetStatistics(
    BudgetStatistics &statistics,
    const std::size_t expected_step,
    const std::filesystem::path &statistics_directory)
{
    const std::filesystem::path source = budgetStatisticsPath(statistics_directory);
    std::ifstream input(source, std::ios::binary);
    require(static_cast<bool>(input), "cannot open '" + source.string() + "'");

    int version = 0;
    parseLine(readLine(input), "GLBM_BUDGET_STATISTICS", version);
    require(version == FORMAT_VERSION, "unsupported format version");
    int nx = 0, ny = 0, nz = 0;
    parseLine(readLine(input), "dimensions", nx, ny, nz);
    require(nx == GLOBAL_NX && ny == GLOBAL_NY && nz == GLOBAL_NZ, "domain dimensions do not match this build");
    dfloat reynolds = 0;
    dfloat u_max = 0;
    double aspect_ratio = 0.0;
    double omega = 0.0;
    parseLine(readLine(input), "reynolds", reynolds);
    parseLine(readLine(input), "u_max", u_max);
    parseLine(readLine(input), "aspect_ratio", aspect_ratio);
    parseLine(readLine(input), "omega", omega);
    require(reynolds == RE && u_max == U_MAX && aspect_ratio == static_cast<double>(SAR),
            "physical parameters do not match this build");

    std::size_t step = 0, start_step = 0, end_step = 0, sample_interval = 0, samples = 0;
    parseLine(readLine(input), "step", step);
    parseLine(readLine(input), "start_step", start_step);
    parseLine(readLine(input), "end_step", end_step);
    parseLine(readLine(input), "sample_interval", sample_interval);
    parseLine(readLine(input), "samples", samples);
    require(step == expected_step, "step does not match the solver checkpoint");
    require(start_step == statistics.start_step && sample_interval == statistics.sample_interval,
            "sampling window does not match case.toml");
    require(statistics.end_step >= end_step && (statistics.end_step == end_step || step <= end_step),
            "the end may only be extended when restarting at or before the previous end");

    int fields = 0;
    parseLine(readLine(input), "fields", fields);
    require(fields == NUM_BUDGET_FIELDS, "field count does not match this build");
    std::istringstream names_parser(readLine(input));
    std::string key;
    names_parser >> key;
    require(key == "field_names", "expected header field 'field_names'");
    for (const char *expected_name : FIELD_NAMES)
    {
        std::string name;
        names_parser >> name;
        require(name == expected_name, "field layout does not match this build");
    }
    std::string precision, layout;
    parseLine(readLine(input), "precision", precision);
    parseLine(readLine(input), "layout", layout);
    require(precision == "float64" && layout == "field_major_zyx", "unsupported storage");
    require(readLine(input) == "data", "missing data marker");

    input.read(reinterpret_cast<char *>(statistics.means.data()),
               static_cast<std::streamsize>(statistics.means.size() * sizeof(double)));
    require(static_cast<bool>(input), "truncated field data");
    char trailing = 0;
    input.read(&trailing, 1);
    require(input.gcount() == 0, "unexpected trailing data");
    statistics.samples = samples;
}

void freeBudgetStatistics(BudgetStatistics &statistics)
{
    waitBudgetStatistics(statistics);
    for (dfloat *buffer : statistics.host_moments)
        checkCuda(cudaHostUnregister(buffer));
    statistics.host_moments.clear();
    statistics.means.clear();
    statistics.means.shrink_to_fit();
    statistics.samples = 0;
}
