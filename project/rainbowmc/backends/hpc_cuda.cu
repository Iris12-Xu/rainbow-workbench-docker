#include <cuda_runtime.h>

#include <chrono>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <memory>
#include <new>

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr int block_size = 256;
constexpr int parameter_count = 6;

__device__ void sin_cos(float angle, float &sine, float &cosine) {
    sincosf(angle, &sine, &cosine);
}

__device__ void sin_cos(double angle, double &sine, double &cosine) {
    sincos(angle, &sine, &cosine);
}

__device__ float radial_bin_coordinate(float angle, float lateral, float axial, float scale) {
    return atan2(abs(lateral), -axial) * scale;
}

__device__ double radial_bin_coordinate(double angle, double lateral, double axial, double scale) {
    const double folded = abs(fmod(abs(angle), 2 * pi) - pi) * scale;
    // The rounded period accumulates a phase error over multiple turns.
    // Within its rounding budget, preserve the direction-based bin convention.
    const double slack = 8 * DBL_EPSILON * (abs(angle) + 2 * pi) * scale;
    if (abs(folded - nearbyint(folded)) <= slack) {
        return atan2(abs(lateral), -axial) * scale;
    }
    return folded;
}

template <class Real>
__device__ void fresnel(Real a, Real b, Real &reflected, Real &transmitted) {
    const Real sum = a + b;
    const Real amplitude = (a - b) / sum;
    reflected = amplitude * amplitude;
    transmitted = Real(4) * a * b / (sum * sum);
}

template <class Real>
__global__ void trace_disk(const double *samples, const double *params, int n, int order,
                           double *power, int32_t *bins, uint8_t *hits) {
    const size_t ray = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if (ray >= size_t(n)) {
        return;
    }

    const double area = samples[ray];
    const Real phi = area == 0.0 ? Real(0) : Real(samples[size_t(n) + ray]);
    const Real weight = Real(samples[size_t(2) * n + ray]) / Real(2);
    const Real index = Real(params[0]);
    const Real axis_u = Real(params[1]);
    const Real axis_v = Real(params[2]);
    const Real axis_k = Real(params[3]);
    const Real chord_squared = Real(params[4]);
    const int bin_count = int(params[5]);
    const Real bin_scale = Real(bin_count) / Real(pi);

    // b² stays in double through the subtraction so points near the rim remain distinct from b²=1.
    const double cos_i_squared = 1.0 - area;
    const Real x = Real(sqrt(cos_i_squared));
    const Real y = sqrt(Real(cos_i_squared) + (index - Real(1)) * (index + Real(1)));
    const Real impact = sqrt(Real(area));
    const Real incidence = atan2(impact, x);
    const Real refraction = atan2(impact, y);

    Real reflect_s, reflect_p, transmit_s, transmit_p;
    fresnel(x, y, reflect_s, transmit_s);
    fresnel(index * index * x, y, reflect_p, transmit_p);
    Real inside_s = weight * transmit_s;
    Real inside_p = weight * transmit_p;
    Real sin_phi, cos_phi;
    sin_cos(phi, sin_phi, cos_phi);
    for (int path = 0; path < order + 2; ++path) {
        Real angle;
        Real outgoing_s, outgoing_p;
        if (path == 0) {
            angle = Real(pi) - Real(2) * incidence;
            outgoing_s = weight * reflect_s;
            outgoing_p = weight * reflect_p;
        } else {
            angle = Real(2) * (refraction - incidence) + Real(path - 1) * (Real(2) * refraction - Real(pi));
            outgoing_s = inside_s * transmit_s;
            outgoing_p = inside_p * transmit_p;
            inside_s *= reflect_s;
            inside_p *= reflect_p;
        }

        Real lateral, axial;
        int bin;
        if (area == 0.0) {
            lateral = Real(0);
            axial = path % 2 ? Real(1) : Real(-1);
            bin = path % 2 ? bin_count - 1 : 0;
        } else {
            sin_cos(angle, lateral, axial);
            bin = int(radial_bin_coordinate(angle, lateral, axial, bin_scale));
        }
        const Real du = lateral * cos_phi - axis_u;
        const Real dv = lateral * sin_phi - axis_v;
        const Real dk = axial - axis_k;
        const size_t output = size_t(path) * n + ray;
        bins[output] = min(bin_count - 1, bin);
        hits[output] = uint8_t(du * du + dv * dv + dk * dk <= chord_squared);
        power[2 * output] = double(outgoing_s);
        power[2 * output + 1] = double(outgoing_p);
    }
    const size_t tail = size_t(order + 2) * n + ray;
    power[2 * tail] = double(inside_s);
    power[2 * tail + 1] = double(inside_p);
}

struct Buffers {
    int n;
    int order;
    int precision;
    double *samples = nullptr;
    double *params = nullptr;
    double *power = nullptr;
    int32_t *bins = nullptr;
    uint8_t *hits = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    size_t sample_bytes() const { return size_t(3) * n * sizeof(double); }
    size_t power_bytes() const { return size_t(order + 3) * n * 2 * sizeof(double); }
    size_t bin_bytes() const { return size_t(order + 2) * n * sizeof(int32_t); }
    size_t hit_bytes() const { return size_t(order + 2) * n * sizeof(uint8_t); }

    ~Buffers() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (samples) cudaFree(samples);
        if (params) cudaFree(params);
        if (power) cudaFree(power);
        if (bins) cudaFree(bins);
        if (hits) cudaFree(hits);
    }
};

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// CUDA error codes are propagated unchanged through the C ABI.
#define CUDA_TRY(operation) do { const auto status = (operation); if (status != cudaSuccess) return status; } while (0)
}

extern "C" int hpc_create(void **context, int n, int order, int precision) {
    if (!context || n <= 0 || order < 0 || order > 256 || (precision != 32 && precision != 64)) {
        return cudaErrorInvalidValue;
    }
    *context = nullptr;
    std::unique_ptr<Buffers> buffers(new (std::nothrow) Buffers{n, order, precision});
    if (!buffers) {
        return cudaErrorMemoryAllocation;
    }
    CUDA_TRY(cudaMalloc(&buffers->samples, buffers->sample_bytes()));
    CUDA_TRY(cudaMalloc(&buffers->params, parameter_count * sizeof(double)));
    CUDA_TRY(cudaMalloc(&buffers->power, buffers->power_bytes()));
    CUDA_TRY(cudaMalloc(&buffers->bins, buffers->bin_bytes()));
    CUDA_TRY(cudaMalloc(&buffers->hits, buffers->hit_bytes()));
    CUDA_TRY(cudaEventCreate(&buffers->start));
    CUDA_TRY(cudaEventCreate(&buffers->stop));
    *context = buffers.release();
    return cudaSuccess;
}

extern "C" int hpc_run(void *context, const double *samples, const double *params,
                       double *power, int32_t *bins, uint8_t *hits, double *timings) {
    // Host arrays are contiguous and owned by the caller. Samples have shape [3, n] (b², phi, weight).
    // Parameters are [m, axis_u, axis_v, axis_k, chord_squared, bin_count]. Power also includes the tail.
    // Outputs use [path, ray, S/P] for power and [path, ray] for the bin and aperture labels.
    if (!context || !samples || !params || !power || !bins || !hits || !timings) {
        return cudaErrorInvalidValue;
    }
    auto &b = *static_cast<Buffers *>(context);

    auto copy_start = Clock::now();
    CUDA_TRY(cudaMemcpy(b.samples, samples, b.sample_bytes(), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaMemcpy(b.params, params, parameter_count * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_TRY(cudaStreamSynchronize(nullptr));
    timings[0] = seconds_since(copy_start);

    const int blocks = (b.n - 1) / block_size + 1;
    CUDA_TRY(cudaEventRecord(b.start));
    if (b.precision == 64) {
        trace_disk<double><<<blocks, block_size>>>(b.samples, b.params, b.n, b.order, b.power, b.bins, b.hits);
    } else {
        trace_disk<float><<<blocks, block_size>>>(b.samples, b.params, b.n, b.order, b.power, b.bins, b.hits);
    }
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaEventRecord(b.stop));
    CUDA_TRY(cudaEventSynchronize(b.stop));
    float kernel_ms;
    CUDA_TRY(cudaEventElapsedTime(&kernel_ms, b.start, b.stop));
    timings[1] = double(kernel_ms) / 1000;

    copy_start = Clock::now();
    CUDA_TRY(cudaMemcpy(power, b.power, b.power_bytes(), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(bins, b.bins, b.bin_bytes(), cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaMemcpy(hits, b.hits, b.hit_bytes(), cudaMemcpyDeviceToHost));
    timings[2] = seconds_since(copy_start);
    return cudaSuccess;
}

extern "C" void hpc_destroy(void *context) {
    delete static_cast<Buffers *>(context);
}

extern "C" const char *hpc_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}
