//
// Created by andrei on 3/27/21.
//

#include "dsp.cuh"
#include "dsp_functors.cuh"
#include <iostream>
#include <string>
#include <stdexcept>
#include <vector>
#include <complex>
#include <cublas_v2.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <algorithm>
#include <utility>
#include "tiled_range.cuh"
#include <thrust/complex.h>
#include <thrust/transform.h>
#include <thrust/tabulate.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/zip_function.h>

inline void check_cufft_error(cufftResult status, const char* message)
{
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error(std::string(message) + " (cuFFT status " + std::to_string(status) + ")");
}

inline void check_cublas_error(cublasStatus_t status, const char* message)
{
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(message) + " (cuBLAS status " + std::to_string(status) + ")");
}

template <typename T>
inline void print_vector(thrust::device_vector<T>& vec, int n)
{
    cudaDeviceSynchronize();
    thrust::copy(vec.begin(), vec.begin() + n, std::ostream_iterator<T>(std::cout, " "));
    std::cout << std::endl;
}

// inline void print_gpu_buff(gpubuf vec, int n)
// {
//     cudaDeviceSynchronize();
//     thrust::copy(vec.begin(), vec.begin() + n, std::ostream_iterator<int>(std::cout, " "));
//     std::cout << std::endl;
// }

namespace
{
size_t requirePositiveSize(size_t value, const char *name)
{
    if (value == 0)
        throw std::runtime_error(std::string(name) + " must be > 0");
    return value;
}

size_t checkedProduct(size_t lhs, size_t rhs, const char *name)
{
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs)
        throw std::runtime_error(std::string(name) + " is too large");
    return lhs * rhs;
}

size_t validateBatchSize(uint64_t value)
{
    if (value == 0)
        throw std::runtime_error("batch must be > 0");
    if (value > std::numeric_limits<size_t>::max())
        throw std::runtime_error("batch is too large");
    return static_cast<size_t>(value);
}

int validateSecondOversampling(size_t trace_length, int second_oversampling)
{
    if (second_oversampling != 1 && second_oversampling != 2 && second_oversampling != 4)
        throw std::runtime_error("second_oversampling must be 1, 2, or 4");
    if (trace_length % static_cast<size_t>(second_oversampling) != 0)
        throw std::runtime_error("trace_length must be divisible by second_oversampling");
    return second_oversampling;
}

void validateSamplerate(double samplerate)
{
    if (!std::isfinite(samplerate) || samplerate <= 0.0)
        throw std::runtime_error("sampling_rate must be > 0");
}
}

struct dsp::WelchState
{
    WelchKind kind;
    size_t start, width, hop, windows;
    unsigned partitions;
    bool detrend;
    double energy = 0;
    gpuvec window;
    gpuvec_c frames[num_streams], second[num_streams];
    thrust::device_vector<thrust::complex<double>> sums[num_streams];
    thrust::device_vector<thrust::complex<double>> partials[num_streams];
    cufftHandle plans[num_streams]{};
    ~WelchState()
    {
        for (auto plan : plans)
            if (plan) cufftDestroy(plan);
    }
};

dsp::dsp(size_t len, uint64_t n,
    double samplerate, int second_oversampling, ResultMode mode, ChannelLayout layout) :
    trace_length{ requirePositiveSize(len, "trace_length") },
    oversampling{ validateSecondOversampling(trace_length, second_oversampling) },
    resampled_trace_length{ trace_length / static_cast<size_t>(oversampling) },
    pitch{ trace_length },
    batch_size{ validateBatchSize(n) },
    total_length{ checkedProduct(batch_size, trace_length, "batch * trace_length") },
    resampled_total_length{ checkedProduct(batch_size, resampled_trace_length, "batch * resampled_trace_length") },
    out_size{ checkedProduct(resampled_trace_length, resampled_trace_length, "resampled_trace_length ** 2") },
    result_mode{ mode },
    channel_layout{ layout },
    complex_fields{ complexFieldCount(layout) },
    physical_channels{ physicalChannelCount(layout) }
{
    validateSamplerate(samplerate);
    if (!hasSecondField() && result_mode != ResultMode::AverageOnly)
        throw std::runtime_error("channel_layout='one_complex' only supports result_mode='average'");
    downconversion_coeffs.resize(trace_length, tcf(0.f));
    firwin.resize(trace_length, tcf(0.f));
    average_state.subtraction_trace1.resize(resampled_total_length, tcf(0.f));
    average_state.tmp1.resize(resampled_trace_length, tcf(0.f));
    if (hasSecondField())
    {
        average_state.subtraction_trace2.resize(resampled_total_length, tcf(0.f));
        average_state.tmp2.resize(resampled_trace_length, tcf(0.f));
    }
    if (hasAllCorrelators())
        all_state.tmp_cross.resize(resampled_trace_length, tcf(0.f));
    if (lagOnly())
    {
        if (resampled_trace_length > std::numeric_limits<int>::max() / 2)
            throw std::runtime_error("Padded lag FFT exceeds cuFFT length limit");
        check_cufft_error(cufftPlan1d(&inverseLag, int(2 * resampled_trace_length), CUFFT_C2C, 1),
                          "Creating inverse lag FFT");
    }
    // Allocate arrays on GPU for every stream
    for (int i = 0; i < num_streams; i++)
    {
        if (hasSecondField())
            average_state.gpu_data_buf[i].resize(total_length, char4{ 0,0,0,0 });
        else
            average_state.gpu_data_buf_one[i].resize(total_length, char2{ 0,0 });
        // Create streams for parallel data processing
        handleError(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
        handleError(cudaEventCreateWithFlags(&input_copy_done[i], cudaEventDisableTiming));
        // Allocate arrays on GPU for every channel of digitizer
        average_state.data1[i].resize(total_length, tcf(0.f));
        if (oversampling != 1)
            average_state.data1_resampled[i].resize(resampled_total_length, tcf(0.f));
        average_state.subtraction_data1[i].resize(resampled_total_length, tcf(0.f));

        if (hasSecondField())
        {
            average_state.data2[i].resize(total_length, tcf(0.f));
            if (oversampling != 1)
                average_state.data2_resampled[i].resize(resampled_total_length, tcf(0.f));
            average_state.subtraction_data2[i].resize(resampled_total_length, tcf(0.f));
        }

        if (hasG1())
        {
            g1_state.g1[i].resize(out_size, tcf(0.f));
        }

        if (hasAllCorrelators())
        {
            all_state.g1_annihilation[i].resize(out_size, tcf(0.f));
            all_state.cross_power[i].resize(resampled_total_length, tcf(0.f));
            all_state.cross_spectrum[i].resize(resampled_total_length, tcf(0.f));
        }

        if (result_mode == ResultMode::G1G2)
        {
            power[i].resize(resampled_total_length);
            g2[i].resize(out_size, tcf(0.f));
        }
        if (lagOnly())
        {
            const int width = int(2 * resampled_trace_length);
            paddedA[i].resize(width * batch_size);
            paddedB[i].resize(width * batch_size);
            const size_t bins = width * lagTiles();
            spectrum1[i].resize(bins);
            if (result_mode == ResultMode::G1G2Tau)
                spectrum2[i].resize(bins);
            check_cufft_error(cufftPlan1d(&forwardLag[i], width, CUFFT_C2C, int(batch_size)), "Creating lag FFT");
            check_cufft_error(cufftSetStream(forwardLag[i], streams[i]), "Setting lag FFT stream");
        }

        // Initialize cuFFT plans
        check_cufft_error(cufftPlan1d(&plans[i], static_cast<int>(trace_length),
            CUFFT_C2C, static_cast<int>(batch_size)),
            "Error initializing cuFFT plan\n");
        // Assign streams to cuFFT plans
        check_cufft_error(cufftSetStream(plans[i], streams[i]),
            "Error assigning a stream to a cuFFT plan\n");
        if (hasAllCorrelators())
        {
            check_cufft_error(cufftPlan1d(&all_state.corr_plans[i], static_cast<int>(resampled_trace_length),
                CUFFT_C2C, static_cast<int>(batch_size)),
                "Error initializing cuFFT plan\n");
            check_cufft_error(cufftSetStream(all_state.corr_plans[i], streams[i]),
                "Error assigning a stream to a cuFFT plan\n");
        }
        if (hasG1())
        {
            // Initialize cuBLAS
            check_cublas_error(cublasCreate(&g1_state.cublas_handles[i]),
                "Error initializing a cuBLAS handle\n");
            // Assign streams to cuBLAS handles
            check_cublas_error(cublasSetStream(g1_state.cublas_handles[i], streams[i]),
                "Error assigning a stream to a cuBLAS handle\n");
        }
    }

    // Scalar reduction accumulators (avoid per-call allocations in getS21)
    this->handleError(cudaMalloc(reinterpret_cast<void**>(&average_state.s21_sum1), sizeof(float2)));
    if (hasSecondField())
        this->handleError(cudaMalloc(reinterpret_cast<void**>(&average_state.s21_sum2), sizeof(float2)));
}

// DSP destructor
dsp::~dsp()
{
    for (const auto stream : streams)
        cudaStreamSynchronize(stream);
    destroyProcessingGraphs();
    welch.reset();
    deleteBuffer();
    if (inverseLag) cufftDestroy(inverseLag);

    if (average_state.s21_sum1 != nullptr)
        cudaFree(average_state.s21_sum1);
    if (average_state.s21_sum2 != nullptr)
        cudaFree(average_state.s21_sum2);

    for (int i = 0; i < num_streams; i++)
    {
        // Destroy cuBLAS
        if (hasG1())
            cublasDestroy(g1_state.cublas_handles[i]);

        // Destroy cuFFT plans
        if (forwardLag[i]) cufftDestroy(forwardLag[i]);
        cufftDestroy(plans[i]);
        if (hasAllCorrelators())
            cufftDestroy(all_state.corr_plans[i]);

        // Destroy GPU streams
        handleError(cudaEventDestroy(input_copy_done[i]));
        handleError(cudaStreamDestroy(streams[i]));
    }
}

// Creates a rectangular window with cutoff frequencies in MHz.
void dsp::setFirwin(float cutoff_l, float cutoff_r, int dig_oversampling)
{
    synchronize();
    hostvec_c window(trace_length);
    const float fs = 1250.f / static_cast<float>(dig_oversampling);
    const auto left = static_cast<int>(std::roundf(static_cast<float>(trace_length) / fs * cutoff_l));
    const auto right = static_cast<int>(std::roundf(static_cast<float>(trace_length) / fs * cutoff_r));
    for (size_t i = 0; i < trace_length; ++i)
    {
        const auto bin = static_cast<int>(i) -
                         (i > trace_length / 2 ? static_cast<int>(trace_length) : 0);
        window[i] = tcf(bin >= left && bin <= right ? 1.f : 0.f);
    }
    thrust::copy(window.begin(), window.end(), firwin.begin());
}

void dsp::setFirwin(const stdvec_c& window)
{
    synchronize();
    const hostvec_c coefficients(window.begin(), window.end());
    thrust::copy(coefficients.begin(), coefficients.end(), firwin.begin());
}

// Error handler
void dsp::handleError(cudaError_t err)
{
    if (err != cudaSuccess)
    {
        std::string name = cudaGetErrorName(err);
        std::string text = cudaGetErrorString(err);
        throw std::runtime_error(name + ": " + text);
    }
}

void dsp::createBuffer(size_t size)
{
    this->handleError(cudaMallocHost((void**)&buffer, size));
}

void dsp::deleteBuffer()
{
    if (buffer != nullptr)
        this->handleError(cudaFreeHost(buffer));
}

hostbuf dsp::getBuffer()
{
    return buffer;
}

void dsp::setIntermediateFrequency(float frequency, int oversampling)
{
    synchronize();
    const float pi = std::acos(-1.f);
    float ovs = static_cast<float>(oversampling);
    hostvec_c hDownConv(trace_length);
    thrust::tabulate(hDownConv.begin(), hDownConv.end(),
        [pi, ovs, frequency] __host__(size_t i) -> tcf
    {
        float t = 0.8f * ovs * static_cast<float>(i);
        return thrust::exp(tcf(0.f, -2.f * pi * frequency * t));
    });
    thrust::copy(hDownConv.begin(), hDownConv.end(), downconversion_coeffs.begin());
}

void dsp::setCorrDowncovertCoeffs(float freq1, float freq2, int oversampling)
{
    synchronize();
    const float pi = std::acos(-1.f);
    float ovs = static_cast<float>(oversampling);
    const int resampled_trace_len = static_cast<int>(resampled_trace_length);
    hostvec_c hDownConv(resampled_total_length);
    thrust::tabulate(hDownConv.begin(), hDownConv.end(),
        [pi, ovs, freq1, resampled_trace_len] __host__(int i) -> tcf
    {
        float t = 0.8f * ovs * static_cast<float>(i % resampled_trace_len);
        return thrust::exp(tcf(0.f, -2.f * pi * freq1 * t));
    });
    corr_downconversion_coeffs1 = hDownConv;

    thrust::fill(hDownConv.begin(), hDownConv.end(), tcf(0.f));
    thrust::tabulate(hDownConv.begin(), hDownConv.end(),
        [pi, ovs, freq2, resampled_trace_len] __host__(int i) -> tcf
    {
        float t = 0.8f * ovs * static_cast<float>(i % resampled_trace_len);
        return thrust::exp(tcf(0.f, -2.f * pi * freq2 * t));
    });
    corr_downconversion_coeffs2 = hDownConv;
}

void dsp::setDownConversionCalibrationParameters(int channel_num, float r, float phi,
    float offset_i, float offset_q)
{
    setCudaGraphReplay(false);
    a_qi[channel_num] = std::tan(phi);
    a_qq[channel_num] = 1 / (r * std::cos(phi));
    c_i[channel_num] = offset_i;
    c_q[channel_num] = offset_q;
}

bool dsp::hasSecondField() const
{
    return complex_fields == 2;
}

bool dsp::hasG1() const
{
    return result_mode == ResultMode::G1G2 || result_mode == ResultMode::AverageG1 || result_mode == ResultMode::AllCorrelators;
}

bool dsp::hasAllCorrelators() const
{
    return result_mode == ResultMode::AllCorrelators;
}

void dsp::requireG1(const char *getter_name) const
{
    if (!hasG1())
        throw std::runtime_error(std::string(getter_name) + " requires result_mode='average_g1', 'average_g1_g2' or 'all_correlators'; current result_mode='" + resultModeName(result_mode) + "'");
}

void dsp::requireAllCorrelators(const char *getter_name) const
{
    if (!hasAllCorrelators())
        throw std::runtime_error(std::string(getter_name) + " requires result_mode='all_correlators'; current result_mode='" + resultModeName(result_mode) + "'");
}

// Fills with zeros the arrays for results output in the GPU memory
void dsp::resetOutput()
{
    synchronize();
    for (int i = 0; i < num_streams; i++)
    {
        thrust::fill(average_state.subtraction_data1[i].begin(), average_state.subtraction_data1[i].end(), tcf(0));
        if (hasSecondField())
            thrust::fill(average_state.subtraction_data2[i].begin(), average_state.subtraction_data2[i].end(), tcf(0));
        if (welch)
            thrust::fill(welch->sums[i].begin(), welch->sums[i].end(), thrust::complex<double>(0));
        thrust::fill(g2[i].begin(), g2[i].end(), tcf(0.f));
        for (auto* values : {&spectrum1[i], &spectrum2[i]})
            thrust::fill(values->begin(), values->end(), thrust::complex<double>(0));
        if (hasG1())
            thrust::fill(g1_state.g1[i].begin(), g1_state.g1[i].end(), tcf(0));
        if (hasAllCorrelators())
        {
            thrust::fill(all_state.g1_annihilation[i].begin(), all_state.g1_annihilation[i].end(), tcf(0));
            thrust::fill(all_state.cross_power[i].begin(), all_state.cross_power[i].end(), tcf(0));
            thrust::fill(all_state.cross_spectrum[i].begin(), all_state.cross_spectrum[i].end(), tcf(0));
        }
    }
}

int dsp::compute(const hostbuf buffer_ptr)
{
    const int stream_num = semaphore;
    switchStream();

    if (hasSecondField())
        copyDataFromBuffer(buffer_ptr, average_state.gpu_data_buf[stream_num], stream_num);
    else
        copyDataFromBuffer(buffer_ptr, average_state.gpu_data_buf_one[stream_num], stream_num);

    if (processing_graphs[stream_num] != nullptr)
        handleError(cudaGraphLaunch(processing_graphs[stream_num], streams[stream_num]));
    else
        enqueueProcessing(stream_num);
    return stream_num;
}

void dsp::setCudaGraphReplay(bool enabled)
{
    if (enabled == isCudaGraphReplayEnabled())
        return;

    synchronize();
    if (!enabled)
    {
        destroyProcessingGraphs();
        return;
    }

    int stream_num = 0;
    try
    {
        for (; stream_num < num_streams; ++stream_num)
            captureProcessingGraph(stream_num);
    }
    catch (const std::exception& error)
    {
        destroyProcessingGraphs();
        throw std::runtime_error("CUDA Graph setup failed on stream " +
                                 std::to_string(stream_num) + ": " + error.what());
    }
}

void dsp::captureProcessingGraph(int stream_num)
{
    const auto stream = streams[stream_num];
    cudaGraph_t graph = nullptr;
    handleError(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    try
    {
        enqueueProcessing(stream_num);
    }
    catch (...)
    {
        // End capture even if a kernel or library call invalidated it.
        cudaStreamEndCapture(stream, &graph);
        if (graph != nullptr)
            cudaGraphDestroy(graph);
        throw;
    }
    handleError(cudaStreamEndCapture(stream, &graph));
    const auto status = cudaGraphInstantiate(&processing_graphs[stream_num], graph, 0);
    cudaGraphDestroy(graph);
    handleError(status);
}

void dsp::destroyProcessingGraphs() noexcept
{
    for (auto& graph : processing_graphs)
    {
        if (graph != nullptr)
            cudaGraphExecDestroy(std::exchange(graph, nullptr));
    }
}

void dsp::enqueueProcessing(int stream_num)
{
    if (hasSecondField())
    {
        splitAndConvertDataToMillivolts(average_state.data1[stream_num], average_state.data2[stream_num], average_state.gpu_data_buf[stream_num], streams[stream_num]);
    }
    else
    {
        splitAndConvertDataToMillivolts(average_state.data1[stream_num], average_state.gpu_data_buf_one[stream_num], streams[stream_num]);
    }

    // Each stream overwrites the raw buffer before using it again. The later
    // in-place spectrum FFT can reuse that buffer at resampling factor one.
    auto& processed1 = oversampling == 1 ? average_state.data1[stream_num] : average_state.data1_resampled[stream_num];
    applyFilter(average_state.data1[stream_num], stream_num);
    accumulateFiltered(average_state.data1[stream_num], processed1, average_state.subtraction_trace1,
                       average_state.subtraction_data1[stream_num], stream_num);
    auto& processed2 = oversampling == 1 ? average_state.data2[stream_num] : average_state.data2_resampled[stream_num];
    if (hasSecondField())
    {
        applyFilter(average_state.data2[stream_num], stream_num);
        accumulateFiltered(average_state.data2[stream_num], processed2, average_state.subtraction_trace2,
                           average_state.subtraction_data2[stream_num], stream_num);
    }

    if (welch)
        accumulateWelch(processed1, processed2, stream_num);
    if (hasG1())
        accumulateMatrix(processed1, processed2, g1_state.g1[stream_num],
                       g1_state.cublas_handles[stream_num], CUBLAS_OP_C);
    if (lagOnly())
        accumulateLags(processed1, processed2, stream_num);
    if (result_mode == ResultMode::G1G2)
        calculateG2gemm(processed1, processed2, power[stream_num], g2[stream_num],
                        streams[stream_num], g1_state.cublas_handles[stream_num]);
    if (hasAllCorrelators())
    {
        accumulateMatrix(processed1, processed2, all_state.g1_annihilation[stream_num],
                       g1_state.cublas_handles[stream_num], CUBLAS_OP_T);

        // Cross-power: conj(data1_resampled) * data2_resampled
        auto cross_power_begin = thrust::make_zip_iterator(
            processed1.begin(),
            processed2.begin(),
            all_state.cross_power[stream_num].begin());
        auto cross_power_end = thrust::make_zip_iterator(
            processed1.end(),
            processed2.end(),
            all_state.cross_power[stream_num].end());
        thrust::for_each(thrust::cuda::par_nosync.on(streams[stream_num]),
            cross_power_begin, cross_power_end,
            thrust::make_zip_function(cross_corr_accum_functor()));

        // Cross-spectrum: conj(fft(data1_resampled)) * fft(data2_resampled)
        calculateFFT(processed1, stream_num, CUFFT_FORWARD, all_state.corr_plans[stream_num]);
        calculateFFT(processed2, stream_num, CUFFT_FORWARD, all_state.corr_plans[stream_num]);
        auto cross_spectrum_begin = thrust::make_zip_iterator(
            processed1.begin(),
            processed2.begin(),
            all_state.cross_spectrum[stream_num].begin());
        auto cross_spectrum_end = thrust::make_zip_iterator(
            processed1.end(),
            processed2.end(),
            all_state.cross_spectrum[stream_num].end());
        thrust::for_each(thrust::cuda::par_nosync.on(streams[stream_num]),
            cross_spectrum_begin, cross_spectrum_end,
            thrust::make_zip_function(cross_corr_accum_functor()));
    }
}

void dsp::waitInputCopy(int stream_num)
{
    handleError(cudaEventSynchronize(input_copy_done[stream_num]));
}

void dsp::synchronize()
{
    for (int i = 0; i < num_streams; i++)
        handleError(cudaStreamSynchronize(streams[i]));
}

// This function uploads data from the specified section of a buffer array to the GPU memory
void dsp::copyDataFromBuffer(const hostbuf buffer_ptr,
    gpubuf& dst, int stream_num)
{
    size_t width = static_cast<size_t>(physical_channels) * trace_length * sizeof(int8_t);
    size_t src_pitch = static_cast<size_t>(physical_channels) * pitch * sizeof(int8_t);
    size_t dst_pitch = width;
    size_t height = batch_size;
    handleError(cudaMemcpy2DAsync(thrust::raw_pointer_cast(dst.data()), dst_pitch,
        static_cast<const void*>(buffer_ptr), src_pitch, width, height,
        cudaMemcpyHostToDevice, streams[stream_num]));
    handleError(cudaEventRecord(input_copy_done[stream_num], streams[stream_num]));
}

void dsp::copyDataFromBuffer(const hostbuf buffer_ptr,
    gpubuf_one& dst, int stream_num)
{
    size_t width = static_cast<size_t>(physical_channels) * trace_length * sizeof(int8_t);
    size_t src_pitch = static_cast<size_t>(physical_channels) * pitch * sizeof(int8_t);
    size_t dst_pitch = width;
    size_t height = batch_size;
    handleError(cudaMemcpy2DAsync(thrust::raw_pointer_cast(dst.data()), dst_pitch,
        static_cast<const void*>(buffer_ptr), src_pitch, width, height,
        cudaMemcpyHostToDevice, streams[stream_num]));
    handleError(cudaEventRecord(input_copy_done[stream_num], streams[stream_num]));
}

// Converts bytes to millivolts and applies IQ calibration before filtering.
void dsp::splitAndConvertDataToMillivolts(gpuvec_c& data_left, gpuvec_c& data_right, const gpubuf& gpu_buf, const cudaStream_t& stream)
{
    auto begin = thrust::make_zip_iterator(gpu_buf.begin(), data_left.begin(), data_right.begin());
    auto end = thrust::make_zip_iterator(gpu_buf.end(), data_left.end(), data_right.end());
    const calibration_functor left(a_qi[0], a_qq[0], c_i[0], c_q[0]);
    const calibration_functor right(a_qi[1], a_qq[1], c_i[1], c_q[1]);
    thrust::for_each(thrust::cuda::par_nosync.on(stream),
        begin, end, thrust::make_zip_function(millivolts_functor(scale, left, right)));
}

void dsp::splitAndConvertDataToMillivolts(gpuvec_c& data, const gpubuf_one& gpu_buf, const cudaStream_t& stream)
{
    auto begin = thrust::make_zip_iterator(gpu_buf.begin(), data.begin());
    auto end = thrust::make_zip_iterator(gpu_buf.end(), data.end());
    const calibration_functor calibration(a_qi[0], a_qq[0], c_i[0], c_q[0]);
    thrust::for_each(thrust::cuda::par_nosync.on(stream),
        begin, end, thrust::make_zip_function(millivolts_one_functor(scale, calibration)));
}

__global__ void multiplyFilterWindow(tcf* data, const tcf* window, size_t trace_length, size_t segment_count)
{
    const size_t bin = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (bin >= trace_length)
        return;

    const auto coefficient = window[bin];
    for (size_t segment = blockIdx.y; segment < segment_count; segment += gridDim.y)
    {
        const auto index = segment * trace_length + bin;
        data[index] = data[index] * coefficient;
    }
}

// Applies the filter with the specified window to the data using FFT convolution
void dsp::applyFilter(gpuvec_c& data, int stream_num)
{
    const auto plan = plans[stream_num];
    // Step 1. Take FFT of each segment
    auto* samples = thrust::raw_pointer_cast(data.data());
    auto* cufft_data = reinterpret_cast<cufftComplex*>(samples);
    auto cufftstat = cufftExecC2C(plan, cufft_data, cufft_data, CUFFT_FORWARD);
    check_cufft_error(cufftstat, "Error executing cufft");
    // Step 2. Multiply each segment by a window
    constexpr size_t threads = 128;
    const dim3 blocks((trace_length + threads - 1) / threads, std::min(batch_size, size_t{65535}));
    multiplyFilterWindow<<<blocks, threads, 0, streams[stream_num]>>>(
        samples, thrust::raw_pointer_cast(firwin.data()), trace_length, batch_size);
    handleError(cudaGetLastError());
    // Step 3. Take inverse FFT of each segment
    check_cufft_error(cufftExecC2C(plan, cufft_data, cufft_data, CUFFT_INVERSE),
                      "Error executing inverse FFT");
}

void dsp::configureWelch(WelchKind kind, int width, int overlap, bool detrend, int start, int stop)
{
    if (!hasSecondField())
        throw std::invalid_argument("Welch requires two_complex");
    if (start < 0 || stop <= start || size_t(stop) > resampled_trace_length)
        throw std::invalid_argument("Require 0 <= start < stop <= processed trace length");
    if (width < 1 || width > stop - start || overlap < 0 || overlap >= width)
        throw std::invalid_argument("Require 0 <= noverlap < nperseg <= stop - start");
    if (isCudaGraphReplayEnabled())
        throw std::runtime_error("Disable CUDA Graph replay before configuring Welch");
    synchronize();
    auto next = std::make_unique<WelchState>();
    next->kind = kind;
    next->start = start;
    next->width = width;
    next->hop = width - overlap;
    next->windows = 1 + (stop - start - width) / next->hop;
    next->detrend = detrend;
    // Expose parallel work across triggers even for short FFTs. Bound scratch
    // space and the final reduction length independently of the batch size.
    next->partitions = static_cast<unsigned>(std::min<size_t>(256, (batch_size + 63) / 64));
    std::vector<float> window(width);
    for (int i = 0; i < width; ++i)
    {
        const double sine = std::sin(std::acos(-1.0) * i / width);
        window[i] = width == 1 ? 1.f : float(sine * sine);
        next->energy += double(window[i]) * window[i];
    }
    next->window.assign(window.begin(), window.end());
    for (int s = 0; s < num_streams; ++s)
    {
        next->frames[s].resize(batch_size * width);
        if (kind == WelchKind::Fields) next->second[s].resize(batch_size * width);
        next->sums[s].resize(width, thrust::complex<double>(0));
        if (next->partitions > 1)
            next->partials[s].resize(size_t(width) * next->partitions);
        check_cufft_error(cufftPlan1d(&next->plans[s], width, CUFFT_C2C, int(batch_size)), "Creating Welch FFT");
        check_cufft_error(cufftSetStream(next->plans[s], streams[s]), "Setting Welch stream");
    }
    welch = std::move(next);
}

namespace
{
// One block per trigger. Reuse the same FFT workspace for successive windows.
constexpr int welchThreads = 128;
__global__ void prepareWelch(const tcf* a, const tcf* b, tcf* frame, const float* window,
                             size_t length, size_t width, bool detrend)
{
    const size_t base = size_t(blockIdx.x) * length;
    frame += size_t(blockIdx.x) * width;
    const unsigned t = threadIdx.x;
    __shared__ double2 partial[welchThreads];
    double2 sum = make_double2(0, 0);
    for (size_t j = t; j < width; j += welchThreads)
    {
        const tcf p = b ? thrust::conj(a[base+j]) * b[base+j] : a[base+j];
        if (!detrend)
            frame[j] = p * window[j];
        else
        {
            frame[j] = p;
            sum.x += p.real();
            sum.y += p.imag();
        }
    }
    if (!detrend) return;
    partial[t] = sum;
    __syncthreads();
    for (unsigned stride = welchThreads/2; stride; stride /= 2)
    {
        if (t < stride)
        {
            partial[t].x += partial[t+stride].x;
            partial[t].y += partial[t+stride].y;
        }
        __syncthreads();
    }
    for (size_t j = t; j < width; j += welchThreads)
        frame[j] = tcf(float(frame[j].real() - partial[0].x / width),
                       float(frame[j].imag() - partial[0].y / width)) * window[j];
}

__global__ void sumWelch(const tcf* fft, const tcf* second, thrust::complex<double>* output, size_t width, size_t batch)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= width) return;
    thrust::complex<double> sum(0);
    const size_t first = batch * blockIdx.y / gridDim.y;
    const size_t end = batch * (blockIdx.y + 1) / gridDim.y;
    for (size_t i = first; i < end; ++i)
    {
        const size_t j = i*width+k;
        const thrust::complex<double> x(fft[j]);
        const thrust::complex<double> y(second ? second[j] : fft[j]);
        sum += thrust::conj(x) * y;
    }
    if (gridDim.y == 1)
        output[k] += sum;
    else
        output[blockIdx.y * width + k] = sum;
}

__global__ void finishWelch(const thrust::complex<double>* partials, thrust::complex<double>* sums,
                            size_t width, unsigned partitions)
{
    const size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= width) return;
    // Fixed order, no inter-block atomics. Scratch is overwritten every window.
    thrust::complex<double> sum(0);
    for (unsigned p = 0; p < partitions; ++p)
        sum += partials[p * width + k];
    sums[k] += sum;
}
}

void dsp::accumulateWelch(const gpuvec_c& a, const gpuvec_c& b, int s)
{
    auto& w = *welch;
    const auto ptr = [](auto& v) { return thrust::raw_pointer_cast(v.data()); };
    for (size_t i = 0; i < w.windows; ++i)
    {
        const size_t offset = w.start + i * w.hop;
        const bool fields = w.kind == WelchKind::Fields;
        auto transform = [&](const tcf* input, const tcf* multiplier, gpuvec_c& frames)
        {
            prepareWelch<<<batch_size,welchThreads,0,streams[s]>>>(
                input, multiplier, ptr(frames), ptr(w.window),
                resampled_trace_length, w.width, w.detrend);
            handleError(cudaGetLastError());
            calculateFFT(frames, s, CUFFT_FORWARD, w.plans[s]);
        };
        transform(ptr(a)+offset, fields ? nullptr : ptr(b)+offset, w.frames[s]);
        if (fields) transform(ptr(b)+offset, nullptr, w.second[s]);
        const dim3 grid((w.width+welchThreads-1)/welchThreads, w.partitions);
        sumWelch<<<grid,welchThreads,0,streams[s]>>>(
            ptr(w.frames[s]), fields ? ptr(w.second[s]) : nullptr,
            w.partitions == 1 ? ptr(w.sums[s]) : ptr(w.partials[s]), w.width, batch_size);
        handleError(cudaGetLastError());
        if (w.partitions > 1)
        {
            finishWelch<<<grid.x,welchThreads,0,streams[s]>>>(
                ptr(w.partials[s]), ptr(w.sums[s]), w.width, w.partitions);
            handleError(cudaGetLastError());
        }
    }
}

std::vector<std::complex<double>> dsp::readWelch(WelchKind kind, double segments, double fs)
{
    if (!welch || welch->kind != kind)
        throw std::runtime_error("Configure the requested Welch estimator before acquisition");
    if (segments == 0) throw std::runtime_error("Welch requires at least one completed batch");
    synchronize();
    const auto& w = *welch;
    std::vector<std::complex<double>> density(w.width);
    for (const auto& sums : w.sums)
    {
        thrust::host_vector<thrust::complex<double>> host = sums;
        for (size_t k = 0; k < w.width; ++k)
            density[(k + w.width/2) % w.width] += std::complex<double>(host[k].real(), host[k].imag());
    }
    const double scale = segments * w.windows * fs * w.energy;
    for (auto& value : density) value /= scale;
    return density;
}

void dsp::calculateFFT(gpuvec_c& data, int stream_num, int direction, cufftHandle& plan)
{
    cufftComplex* cufft_data = reinterpret_cast<cufftComplex*>(thrust::raw_pointer_cast(data.data()));
    auto cufftstat = cufftExecC2C(plan, cufft_data, cufft_data, direction);
    check_cufft_error(cufftstat, "Error executing cufft");
}

template <int Factor>
__global__ void finishFiltered(const tcf* filtered, const tcf* oscillator, const tcf* subtraction,
                               tcf* processed, tcf* accumulated, size_t count,
                               size_t resampled_length, float fft_scale)
{
    for (size_t sample = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         sample < count; sample += static_cast<size_t>(blockDim.x) * gridDim.x)
    {
        const size_t first = sample * Factor;
        const size_t phase_index = (sample % resampled_length) * Factor;
        auto value = (filtered[first] * fft_scale) * oscillator[phase_index];
        for (int j = 1; j < Factor; ++j)
        {
            const size_t i = first + j;
            value += (filtered[i] * fft_scale) * oscillator[phase_index + j];
        }
        value = value / static_cast<float>(Factor) - subtraction[sample];
        accumulated[sample] += value;
        processed[sample] = value;
    }
}

void dsp::accumulateFiltered(const gpuvec_c& filtered, gpuvec_c& processed, const gpuvec_c& subtraction,
                             gpuvec_c& accumulated, int stream_num)
{
    constexpr size_t threads = 256;
    const auto blocks = std::min((resampled_total_length + threads - 1) / threads, size_t{65535});
    const auto ptr = [](auto& data) { return thrust::raw_pointer_cast(data.data()); };
    const float fft_scale = 1.f / static_cast<float>(trace_length);
    const auto launch = [&]<int Factor>()
    {
        finishFiltered<Factor><<<blocks, threads, 0, streams[stream_num]>>>(
            ptr(filtered), ptr(downconversion_coeffs), ptr(subtraction), ptr(processed),
            ptr(accumulated), resampled_total_length, resampled_trace_length, fft_scale);
    };
    switch (oversampling)
    {
        case 1: launch.template operator()<1>(); break;
        case 2: launch.template operator()<2>(); break;
        case 4: launch.template operator()<4>(); break;
        default: throw std::runtime_error("Unsupported second oversampling");
    }
    handleError(cudaGetLastError());
}

void dsp::accumulateMatrix(const gpuvec_c& data1, const gpuvec_c& data2, gpuvec_c& output,
                          cublasHandle_t handle, cublasOperation_t right_op)
{
    using namespace std::string_literals;
    // Compute correlation for the signal and add it to the output
    auto cublas_status = cublasCgemm3m(handle,
        CUBLAS_OP_N, right_op, resampled_trace_length, resampled_trace_length, batch_size,
        &alpha, reinterpret_cast<const cuComplex*>(thrust::raw_pointer_cast(data1.data())), resampled_trace_length,
        reinterpret_cast<const cuComplex*>(thrust::raw_pointer_cast(data2.data())), resampled_trace_length,
        &beta, reinterpret_cast<cuComplex*>(thrust::raw_pointer_cast(output.data())), resampled_trace_length);
    // Check for errors
    check_cublas_error(cublas_status,
        "Error in correlator matrix multiplication");
}

void dsp::calculateG2gemm(gpuvec_c& data_1, gpuvec_c& data_2, gpuvec_c& cross_power, gpuvec_c& output, const cudaStream_t& stream, cublasHandle_t& handle)
{
    thrust::transform(thrust::cuda::par_nosync.on(stream),
        data_1.begin(), data_1.end(), data_2.begin(), cross_power.begin(), cross_power_functor());
    // Both factors are cross-power from the same segment.
    accumulateMatrix(cross_power, cross_power, output, handle, CUBLAS_OP_T);
}

// Zero padding prevents products across segment boundaries.
__global__ void padLagInputs(const tcf* a, const tcf* b, tcf* x, tcf* y, size_t n, size_t count)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    size_t dst = i + (i / n) * n;
    x[dst] = y ? a[i] : thrust::conj(a[i]) * b[i];
    x[dst+n] = tcf(0);
    if (y)
    {
        y[dst] = b[i];
        y[dst+n] = tcf(0);
    }
}

// For the unconjugated power product the second factor is P(-f).
__global__ void accumulateSpectrum(const tcf* x, const tcf* y, thrust::complex<double>* sum, size_t width, size_t batch)
{
    size_t f = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (f >= width) return;
    size_t reverse = f ? width - f : 0;
    thrust::complex<double> total(0);
    for (size_t base = blockIdx.y * width; base < width * batch; base += gridDim.y * width)
        total += thrust::complex<double>(x[base+f] * (y ? thrust::conj(y[base+f]) : x[base+reverse]));
    sum[blockIdx.y * width + f] += total;
}

void dsp::accumulateLags(const gpuvec_c& a, const gpuvec_c& b, int s)
{
    const size_t n = resampled_trace_length;
    auto* x = thrust::raw_pointer_cast(paddedA[s].data());
    auto* y = thrust::raw_pointer_cast(paddedB[s].data());
    for (int order = 1; order <= (result_mode == ResultMode::G1G2Tau ? 2 : 1); ++order)
    {
        auto* other = order == 1 ? y : nullptr;
        auto& spectrum = order == 1 ? spectrum1[s] : spectrum2[s];
        padLagInputs<<<(resampled_total_length+255)/256,256,0,streams[s]>>>(
            thrust::raw_pointer_cast(a.data()), thrust::raw_pointer_cast(b.data()), x, other, n, resampled_total_length);
        handleError(cudaGetLastError());
        calculateFFT(paddedA[s], s, CUFFT_FORWARD, forwardLag[s]);
        if (other) calculateFFT(paddedB[s], s, CUFFT_FORWARD, forwardLag[s]);
        accumulateSpectrum<<<dim3((2*n+255)/256, lagTiles()),256,0,streams[s]>>>(
            x, other, thrust::raw_pointer_cast(spectrum.data()), 2*n, batch_size);
        handleError(cudaGetLastError());
    }
}

struct StreamTracePointers
{
    const tcf* traces[num_streams];

    __device__ tcf sumFrom(tcf value, size_t index, int first_stream) const
    {
        for (int stream = first_stream; stream < num_streams; ++stream)
            value += traces[stream][index];
        return value;
    }

    __device__ tcf sum(size_t index) const
    {
        return sumFrom(traces[0][index], index, 1);
    }
};

static StreamTracePointers tracePointers(const gpuvec_c* traces)
{
    StreamTracePointers pointers{};
    for (int stream = 0; stream < num_streams; ++stream)
        pointers.traces[stream] = thrust::raw_pointer_cast(traces[stream].data());
    return pointers;
}

__global__ void reduceCorrelator(StreamTracePointers traces,
                                 tcf* result, size_t count, tcf divisor, float iterations,
                                 size_t transpose_side, bool conjugate)
{
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<size_t>(blockDim.x) * gridDim.x)
    {
        const size_t src = transpose_side ? i % transpose_side * transpose_side + i / transpose_side : i;
        auto value = traces.sumFrom(tcf(0.f), src, 0) / divisor;
        if (conjugate)
            value = thrust::conj(value);
        result[i] = value / iterations;
    }
}

void dsp::requireG2Matrix() const
{
    if (result_mode != ResultMode::G1G2)
        throw std::runtime_error("G2 matrix requires result_mode='average_g1_g2'");
}

void dsp::readG2(std::complex<float>* output, float iterations)
{
    requireG2Matrix();
    synchronize();
    copyCorrelator(g2, output, iterations);
}

__global__ void diagonalMeans(StreamTracePointers matrices, tcf* output, size_t n, float segments)
{
    size_t k = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= n) return;
    thrust::complex<double> sum(0);
    for (size_t t = 0; t < n-k; ++t)
        sum += thrust::complex<double>(matrices.sum(t*n+t+k));
    output[k] = tcf(sum / (double(segments) * (n-k)));
}

// Combine independent batch stripes only when the caller requests a curve.
struct SpectrumPointers
{
    const thrust::complex<double>* traces[num_streams];
};

__global__ void mergeSpectra(SpectrumPointers spectra, tcf* output, size_t width,
                             size_t tiles, double segments)
{
    size_t f = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (f >= width) return;
    thrust::complex<double> sum(0);
    for (size_t tile = 0; tile < tiles; ++tile)
        for (int stream = 0; stream < num_streams; ++stream)
            sum += spectra.traces[stream][tile * width + f];
    output[f] = tcf(sum / segments);
}

void dsp::readLag(std::complex<float>* output, float iterations, bool second)
{
    const size_t n = resampled_trace_length;
    if (!lagOnly())
    {
        if (second) requireG2Matrix();
        else requireG1("get_g1_tau_array");
    }
    else if (second && result_mode != ResultMode::G1G2Tau)
        throw std::runtime_error("G2 delays require result_mode='g1_g2_tau' or 'average_g1_g2'");
    synchronize();
    auto& scratch = g1_state.readback;
    scratch.resize(lagOnly() ? 2*n : n);
    auto* dst = thrust::raw_pointer_cast(scratch.data());
    if (lagOnly())
    {
        SpectrumPointers spectra{};
        for (int i = 0; i < num_streams; ++i)
            spectra.traces[i] = thrust::raw_pointer_cast((second ? spectrum2[i] : spectrum1[i]).data());
        mergeSpectra<<<(2*n+255)/256,256>>>(spectra,
            dst, 2*n, lagTiles(), double(batch_size) * iterations);
        handleError(cudaGetLastError());
        calculateFFT(scratch, 0, CUFFT_INVERSE, inverseLag);
    }
    else
    {
        diagonalMeans<<<(n+255)/256,256>>>(tracePointers(second ? g2 : g1_state.g1), dst, n, batch_size * iterations);
        handleError(cudaGetLastError());
    }
    handleError(cudaMemcpy(output, dst, n*sizeof(tcf), cudaMemcpyDeviceToHost));
    if (lagOnly())
        for (size_t k = 0; k < n; ++k)
            output[k] /= float(2*n*(n-k));
}

hostvec_c dsp::getCumulativeTrace(const gpuvec_c* traces)
{
    hostvec_c result(traces[0].size());
    copyCorrelator(traces, result.data(), 1.f);
    return result;
}

void dsp::copyCorrelator(const gpuvec_c* traces, void* output, float iterations,
                         size_t transpose_side, bool conjugate)
{
    const size_t count = traces[0].size();
    g1_state.readback.resize(count);
    constexpr size_t threads = 256;
    const auto blocks = std::min((count + threads - 1) / threads, size_t{65535});
    auto* scratch = thrust::raw_pointer_cast(g1_state.readback.data());
    reduceCorrelator<<<blocks, threads>>>(tracePointers(traces), scratch, count, tcf(batch_size),
                                         iterations, transpose_side, conjugate);
    handleError(cudaGetLastError());
    handleError(cudaMemcpy(output, scratch, count * sizeof(tcf), cudaMemcpyDeviceToHost));
}

hostvec_c dsp::getG1Result()
{
    requireG1("get_g1_correlator");
    synchronize();
    return getCumulativeTrace(g1_state.g1);
}

std::tuple<hostvec_c, hostvec_c, hostvec_c> dsp::getG1OtherResults()
{
    requireAllCorrelators("get_g1_other_correlators");
    const auto main = getG1Result();
    auto annihilation = getCumulativeTrace(all_state.g1_annihilation);
    hostvec_c reordered(main.size());
    hostvec_c creation(annihilation.size());
    const auto side = static_cast<size_t>(resampled_trace_length);
    // Both getter paths expose the native column-major buffers as row-major matrices.
    // Tile the transpose so the strided input lines stay in cache for nearby outputs.
    constexpr size_t tile = 32;
    for (size_t row_start = 0; row_start < side; row_start += tile)
    {
        const auto row_end = std::min(row_start + tile, side);
        for (size_t col_start = 0; col_start < side; col_start += tile)
        {
            const auto col_end = std::min(col_start + tile, side);
            for (size_t row = row_start; row < row_end; ++row)
            {
                for (size_t col = col_start; col < col_end; ++col)
                {
                    const auto dst = row * side + col;
                    const auto src = col * side + row;
                    reordered[dst] = main[src];
                    creation[dst] = thrust::conj(annihilation[src]);
                }
            }
        }
    }
    return {std::move(reordered), std::move(creation), std::move(annihilation)};
}

int dsp::getG1ReadbackSide(bool other) const
{
    if (other)
        requireAllCorrelators("get_g1_other_correlators_array");
    else
        requireG1("get_g1_correlator_array");
    return static_cast<int>(resampled_trace_length);
}

void dsp::readG1(std::complex<float>* output, float iterations)
{
    static_assert(sizeof(tcf) == sizeof(std::complex<float>));
    requireG1("get_g1_correlator_array");
    synchronize();
    copyCorrelator(g1_state.g1, output, iterations);
}

void dsp::readG1Other(std::complex<float>* output, float iterations)
{
    requireAllCorrelators("get_g1_other_correlators_array");
    synchronize();
    copyCorrelator(g1_state.g1, output, iterations, resampled_trace_length);
    copyCorrelator(all_state.g1_annihilation, output + out_size, iterations, resampled_trace_length, true);
    copyCorrelator(all_state.g1_annihilation, output + 2 * out_size, iterations);
}

__global__ void sumTracesReduce(
    StreamTracePointers traces,
    tcf* __restrict__ output,
    int trace_length,
    int batch_size)
{
    int idx = blockIdx.x;
    if (idx >= trace_length) return;

    tcf local(0.0f, 0.0f);
    for (int i = threadIdx.x; i < batch_size; i += blockDim.x)
    {
        int glob_idx = i * trace_length + idx;
        local += traces.sum(glob_idx);
    }

    extern __shared__ tcf smem[];
    smem[threadIdx.x] = local;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }

    if (threadIdx.x == 0)
        output[idx] = smem[0] * (1.0f / static_cast<float>(batch_size));
}

__global__ void s21Reduce(
    StreamTracePointers field1,
    StreamTracePointers field2,
    float2* __restrict__ out1,
    float2* __restrict__ out2,
    size_t n)
{
    float2 local1{ 0.f, 0.f };
    float2 local2{ 0.f, 0.f };

    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x)
    {
        tcf v1 = field1.sum(i);
        local1.x += v1.real();
        local1.y += v1.imag();

        tcf v2 = field2.sum(i);
        local2.x += v2.real();
        local2.y += v2.imag();
    }

    __shared__ float2 smem1[256];
    __shared__ float2 smem2[256];
    smem1[threadIdx.x] = local1;
    smem2[threadIdx.x] = local2;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            smem1[threadIdx.x].x += smem1[threadIdx.x + s].x;
            smem1[threadIdx.x].y += smem1[threadIdx.x + s].y;
            smem2[threadIdx.x].x += smem2[threadIdx.x + s].x;
            smem2[threadIdx.x].y += smem2[threadIdx.x + s].y;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        atomicAdd(&out1->x, smem1[0].x);
        atomicAdd(&out1->y, smem1[0].y);
        atomicAdd(&out2->x, smem2[0].x);
        atomicAdd(&out2->y, smem2[0].y);
    }
}

__global__ void s21ReduceOne(
    StreamTracePointers field1,
    float2* __restrict__ out,
    size_t n)
{
    float2 local{ 0.f, 0.f };

    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x)
    {
        tcf v = field1.sum(i);
        local.x += v.real();
        local.y += v.imag();
    }

    __shared__ float2 smem[256];
    smem[threadIdx.x] = local;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (threadIdx.x < s)
        {
            smem[threadIdx.x].x += smem[threadIdx.x + s].x;
            smem[threadIdx.x].y += smem[threadIdx.x + s].y;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        atomicAdd(&out->x, smem[0].x);
        atomicAdd(&out->y, smem[0].y);
    }
}

std::pair<stdvec_c, stdvec_c> dsp::getAverageField()
{
    synchronize();
    const int length = getResampledTraceLength();
    stdvec_c h_tmp1(length);
    stdvec_c h_tmp2(hasSecondField() ? length : 0);
    sumTracesReduce<<<length, 256, 256 * sizeof(tcf)>>>(
        tracePointers(average_state.subtraction_data1),
        thrust::raw_pointer_cast(average_state.tmp1.data()), length, batch_size);
    handleError(cudaGetLastError());
    // Copy reduced averages to host vectors.
    handleError(cudaMemcpy(h_tmp1.data(), thrust::raw_pointer_cast(average_state.tmp1.data()), length * sizeof(tcf), cudaMemcpyDeviceToHost));
    if (hasSecondField())
    {
        sumTracesReduce<<<length, 256, 256 * sizeof(tcf)>>>(
            tracePointers(average_state.subtraction_data2),
            thrust::raw_pointer_cast(average_state.tmp2.data()), length, batch_size);
        handleError(cudaGetLastError());
        handleError(cudaMemcpy(h_tmp2.data(), thrust::raw_pointer_cast(average_state.tmp2.data()), length * sizeof(tcf), cudaMemcpyDeviceToHost));
    }
    return { h_tmp1, h_tmp2 };
}


std::pair<std::complex<float>, std::complex<float>> dsp::getS21()
{
    synchronize();
    const size_t n = average_state.subtraction_data1[0].size();
    if (n == 0)
        return { std::complex<float>(0.f, 0.f), std::complex<float>(0.f, 0.f) };

    this->handleError(cudaMemset(average_state.s21_sum1, 0, sizeof(float2)));
    if (hasSecondField())
        this->handleError(cudaMemset(average_state.s21_sum2, 0, sizeof(float2)));

    constexpr int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    if (blocks > 1024) blocks = 1024;

    if (hasSecondField())
    {
        s21Reduce<<<blocks, threads>>>(
            tracePointers(average_state.subtraction_data1),
            tracePointers(average_state.subtraction_data2),
            average_state.s21_sum1,
            average_state.s21_sum2,
            n);
    }
    else
    {
        s21ReduceOne<<<blocks, threads>>>(
            tracePointers(average_state.subtraction_data1),
            average_state.s21_sum1,
            n);
    }
    this->handleError(cudaGetLastError());

    float2 h1{ 0.f, 0.f };
    float2 h2{ 0.f, 0.f };
    this->handleError(cudaMemcpy(&h1, average_state.s21_sum1, sizeof(float2), cudaMemcpyDeviceToHost));
    if (hasSecondField())
        this->handleError(cudaMemcpy(&h2, average_state.s21_sum2, sizeof(float2), cudaMemcpyDeviceToHost));

    float inv_points = 1.0f / static_cast<float>(n);
    return {
        std::complex<float>(h1.x * inv_points, h1.y * inv_points),
        std::complex<float>(h2.x * inv_points, h2.y * inv_points)
    };
}

hostvec_c dsp::getCrossPower()
{
    requireAllCorrelators("get_cross_power");
    synchronize();
    const int length = getResampledTraceLength();
    stdvec_c h_cross_power(length);
    sumTracesReduce<<<length, 256, 256 * sizeof(tcf)>>>(
        tracePointers(all_state.cross_power),
        thrust::raw_pointer_cast(all_state.tmp_cross.data()),
        length,
        batch_size);
    handleError(cudaGetLastError());
    handleError(cudaMemcpy(h_cross_power.data(), thrust::raw_pointer_cast(all_state.tmp_cross.data()), length * sizeof(tcf), cudaMemcpyDeviceToHost));
    return h_cross_power;
}

hostvec_c dsp::getCrossSpectrum()
{
    requireAllCorrelators("get_cross_spectrum");
    synchronize();
    const int length = getResampledTraceLength();
    stdvec_c h_cross_spectrum(length);
    sumTracesReduce<<<length, 256, 256 * sizeof(tcf)>>>(
        tracePointers(all_state.cross_spectrum),
        thrust::raw_pointer_cast(all_state.tmp_cross.data()),
        length,
        batch_size);
    handleError(cudaGetLastError());
    handleError(cudaMemcpy(h_cross_spectrum.data(), thrust::raw_pointer_cast(all_state.tmp_cross.data()), length * sizeof(tcf), cudaMemcpyDeviceToHost));
    return h_cross_spectrum;
}

std::vector<hostvec_c> dsp::getCumulativeSubtrData()
{
    std::vector<hostvec_c> subtr_data;
    gpuvec_c f1(average_state.subtraction_data1[0].size(), tcf(0));
    gpuvec_c f2(hasSecondField() ? average_state.subtraction_data2[0].size() : 0, tcf(0));
    synchronize();
    for (int i = 0; i < num_streams; i++)
    {
        thrust::transform(average_state.subtraction_data1[i].begin(), average_state.subtraction_data1[i].end(), f1.begin(), f1.begin(), thrust::plus<tcf>());
        if (hasSecondField())
            thrust::transform(average_state.subtraction_data2[i].begin(), average_state.subtraction_data2[i].end(), f2.begin(), f2.begin(), thrust::plus<tcf>());
    }

    hostvec_c s1 = f1;
    subtr_data.push_back(s1);
    if (hasSecondField())
    {
        hostvec_c s2 = f2;
        subtr_data.push_back(s2);
    }
    return subtr_data;
}

// Returns the useful length of the data in a segment
// (trace is assumed complex valued)
int dsp::getTraceLength()
{
    return trace_length;
}

// Returns the total length of the data comprised of several segments
// (trace is assumed complex valued)
int dsp::getTotalLength()
{
    return total_length;
}

int dsp::getOutSize()
{
    return out_size;
}

void dsp::setAmplitude(int ampl)
{
    setCudaGraphReplay(false);
    scale = static_cast<float>(ampl) / 128.f; // max int8 is 127
}

void dsp::setSubtractionTrace(hostvec_c trace[num_channels])
{
    synchronize();
    thrust::copy(trace[0].begin(), trace[0].end(), average_state.subtraction_trace1.begin());
    if (hasSecondField())
        thrust::copy(trace[1].begin(), trace[1].end(), average_state.subtraction_trace2.begin());
}

void dsp::getSubtractionTrace(std::vector<stdvec_c>& trace)
{
    synchronize();
    hostvec_c h_subtr_trace1 = average_state.subtraction_trace1;
    trace.push_back(stdvec_c(h_subtr_trace1.begin(), h_subtr_trace1.end()));
    if (hasSecondField())
    {
        hostvec_c h_subtr_trace2 = average_state.subtraction_trace2;
        trace.push_back(stdvec_c(h_subtr_trace2.begin(), h_subtr_trace2.end()));
    }
}

void dsp::resetSubtractionTrace()
{
    thrust::fill(average_state.subtraction_trace1.begin(), average_state.subtraction_trace1.end(), tcf(0));
    if (hasSecondField())
        thrust::fill(average_state.subtraction_trace2.begin(), average_state.subtraction_trace2.end(), tcf(0));
}
