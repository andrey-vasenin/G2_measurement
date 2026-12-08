//
// Created by andrei on 4/13/21.
//
#include <chrono>
#include <memory>
#include <iostream>
#include <functional>
#include <vector>
#include <span>
#include <numeric>
#include <complex>
#include <cstdint>
#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>
#include <string>
#include "dsp.cuh"
#include "dsp_functors.cuh"
#include "digitizer.h"
#include "measurement.cuh"
#include "tiled_range.cuh"
#include <thrust/zip_function.h>
#include <future>
#include <thread>


namespace
{
ResultMode parseResultMode(std::string mode)
{
    std::transform(mode.begin(), mode.end(), mode.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::replace(mode.begin(), mode.end(), '-', '_');

    if (mode == "average" || mode == "average_only" || mode == "s21")
        return ResultMode::AverageOnly;
    if (mode == "average_g1" || mode == "regular" || mode == "pulse")
        return ResultMode::AverageG1;
    if (mode == "average_g1_g2") return ResultMode::G1G2;
    if (mode == "g1_tau") return ResultMode::G1Tau;
    if (mode == "g1_g2_tau") return ResultMode::G1G2Tau;
    if (mode == "all" || mode == "all_correlators")
        return ResultMode::AllCorrelators;

    throw std::runtime_error("Unsupported result_mode '" + mode + "'. Supported modes: average, average_g1, all_correlators, average_g1_g2, g1_tau, g1_g2_tau");
}

ChannelLayout parseChannelLayout(std::string layout)
{
    std::transform(layout.begin(), layout.end(), layout.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::replace(layout.begin(), layout.end(), '-', '_');

    if (layout == "two_complex" || layout == "two_fields" || layout == "dual_iq" ||
        layout == "4ch" || layout == "four_physical")
        return ChannelLayout::TwoComplexFields;
    if (layout == "one_complex" || layout == "one_field" || layout == "single_iq" ||
        layout == "2ch" || layout == "two_physical")
        return ChannelLayout::OneComplexField;

    throw std::runtime_error("Unsupported channel_layout '" + layout + "'. Supported layouts: two_complex, one_complex");
}

void validateModeForChannelLayout(ResultMode mode, ChannelLayout layout)
{
    if (layout == ChannelLayout::OneComplexField && mode != ResultMode::AverageOnly)
        throw std::runtime_error("channel_layout='one_complex' only supports result_mode='average'");
}

void validateSecondOversampling(int second_oversampling)
{
    if (second_oversampling != 1 && second_oversampling != 2 && second_oversampling != 4)
        throw std::runtime_error("second_oversampling must be 1, 2, or 4");
}

void validateAverages(uint64_t averages, uint64_t batch)
{
    if (averages == 0)
        throw std::runtime_error("averages must be > 0");
    if (batch == 0)
        throw std::runtime_error("batch must be > 0");
    if (averages % batch != 0)
        throw std::runtime_error("averages must be divisible by batch");
}

size_t validateSegment(long segment)
{
    if (segment <= 0)
        throw std::runtime_error("segment must be > 0");
    return static_cast<size_t>(segment);
}

size_t validateSegmentSize(size_t segment)
{
    if (segment == 0)
        throw std::runtime_error("segment must be > 0");
    return segment;
}

void validateSegmentOversampling(size_t segment, int second_oversampling)
{
    validateSecondOversampling(second_oversampling);
    if (segment % static_cast<size_t>(second_oversampling) != 0)
        throw std::runtime_error("segment must be divisible by second_oversampling");
}

void validateDigitizerOversampling(int dig_oversampling)
{
    if (dig_oversampling <= 0)
        throw std::runtime_error("digitizer_oversampling must be > 0");
}

void validateSamplingRate(double sampling_rate)
{
    if (sampling_rate <= 0.0)
        throw std::runtime_error("sampling_rate must be > 0");
}

void validateSizeEquals(size_t actual, size_t expected, const char *name)
{
    if (actual != expected)
        throw std::runtime_error(std::string(name) + " must contain exactly " + std::to_string(expected) + " elements");
}

size_t checkedNotifySize(size_t segment, uint64_t batch, int physical_channels)
{
    if (physical_channels <= 0)
        throw std::runtime_error("physical_channels must be > 0");
    const size_t bytes_per_sample = static_cast<size_t>(physical_channels);
    if (batch > std::numeric_limits<size_t>::max())
        throw std::runtime_error("batch is too large");
    size_t batch_size = static_cast<size_t>(batch);
    if (segment != 0 && batch_size > std::numeric_limits<size_t>::max() / segment)
        throw std::runtime_error("segment * batch is too large");
    size_t samples = segment * batch_size;
    if (samples > std::numeric_limits<size_t>::max() / bytes_per_sample)
        throw std::runtime_error("notify_size is too large");
    return bytes_per_sample * samples;
}

size_t checkedBufferBytes(size_t notify_bytes, uint64_t notifications)
{
    constexpr auto max_bytes = std::min<uint64_t>(std::numeric_limits<size_t>::max(),
                                                  std::numeric_limits<int64_t>::max());
    if (notifications == 0 || notifications > max_bytes / notify_bytes)
        throw std::runtime_error("fifo_buffer_notifications must be positive and fit in the transfer buffer size");
    return notify_bytes * static_cast<size_t>(notifications);
}

std::unique_ptr<Digitizer> makeDigitizerFromHandle(std::uintptr_t dig_handle)
{
    if (dig_handle == 0)
        throw std::runtime_error("digitizer_handle must be nonzero");
    return std::make_unique<Digitizer>(reinterpret_cast<void *>(dig_handle));
}
}



Measurement::Measurement(std::unique_ptr<Digitizer> dig_guard, uint64_t averages, uint64_t batch,
                         int second_oversampling, const std::string &result_mode,
                         const std::string &channel_layout_name, uint64_t fifo_buffer_notifications)
{
    if (dig_guard == nullptr)
        throw std::runtime_error("digitizer must not be null");

    ResultMode parsed_mode = parseResultMode(result_mode);
    ChannelLayout parsed_layout = parseChannelLayout(channel_layout_name);
    validateModeForChannelLayout(parsed_mode, parsed_layout);
    segment_size = dig_guard->getSegmentSize();
    dig_guard->handleError();
    sampling_rate = static_cast<double>(dig_guard->getSamplingRate());
    dig_guard->handleError();
    segment_size = validateSegmentSize(segment_size);
    validateSamplingRate(sampling_rate);
    validateSegmentOversampling(segment_size, second_oversampling);
    validateAverages(averages, batch);

    batch_size = batch;
    channel_layout = parsed_layout;
    complex_fields = complexFieldCount(channel_layout);
    physical_channels = physicalChannelCount(channel_layout);
    second_ovs = second_oversampling;
    notify_size = checkedNotifySize(segment_size, batch_size, physical_channels);
    if (notify_size > std::numeric_limits<uint32>::max())
        throw std::runtime_error("notify_size exceeds the digitizer's 32-bit transfer limit");
    if (fifo_buffer_notifications != 4 && notify_size % 4096 != 0)
        throw std::runtime_error("Changing fifo_buffer_notifications requires 4096-byte aligned notifications");
    const size_t buffer_bytes = checkedBufferBytes(notify_size, fifo_buffer_notifications);
    segments_count = averages;
    iters_num = averages / batch_size;
    iters_done = 0;
    dig_guard->setTimeout(5000); // ms
    dig_guard->handleError();

    std::unique_ptr<dsp> processor_guard(new dsp(segment_size, batch_size, sampling_rate, second_oversampling, parsed_mode, channel_layout));
    processor = std::move(processor_guard);
    dig = std::move(dig_guard);
    initializeBuffer(buffer_bytes);

    func = [this](int8_t *data) mutable
    {
        dsp &active_processor = requireProcessor();
        int stream_num = active_processor.compute(data);
        active_processor.waitInputCopy(stream_num);
    };

    test_input.resize(notify_size * 2, 0);
}

Measurement::Measurement(Digitizer *dig_, uint64_t averages, uint64_t batch,
                         int second_oversampling, const std::string &result_mode,
                         const std::string &channel_layout, uint64_t fifo_buffer_notifications)
    : Measurement(std::unique_ptr<Digitizer>(dig_), averages, batch, second_oversampling,
                  result_mode, channel_layout, fifo_buffer_notifications)
{
}

void Measurement::setDigParameters()
{
    const std::lock_guard lock(state_mutex);
    Digitizer &active_digitizer = requireDigitizer();
    int channels[] = {0, 1, 2, 3};
    int amps[] = {1000, 1000, 1000, 1000};

    active_digitizer.setupChannels(channels, amps, 4);

    active_digitizer.setSamplingRate(1250000000 / 4);
    active_digitizer.setupSingleRecFifoMode(32);
    active_digitizer.setSegmentSize(800);

}

Measurement::Measurement(std::uintptr_t dig_handle, uint64_t averages, uint64_t batch,
                         int second_oversampling, const std::string &result_mode,
                         const std::string &channel_layout, uint64_t fifo_buffer_notifications)
    : Measurement(makeDigitizerFromHandle(dig_handle), averages, batch,
                  second_oversampling, result_mode, channel_layout, fifo_buffer_notifications)
{
}

// Constructor for test measurement
Measurement::Measurement(uint64_t averages, uint64_t batch, long segment, int dig_oversampling,
                int second_oversampling, const std::string &result_mode,
                const std::string &channel_layout_name)
{
    ResultMode parsed_mode = parseResultMode(result_mode);
    ChannelLayout parsed_layout = parseChannelLayout(channel_layout_name);
    validateModeForChannelLayout(parsed_mode, parsed_layout);
    validateDigitizerOversampling(dig_oversampling);
    segment_size = validateSegment(segment);
    validateSegmentOversampling(segment_size, second_oversampling);
    validateAverages(averages, batch);

    batch_size = batch;
    channel_layout = parsed_layout;
    complex_fields = complexFieldCount(channel_layout);
    physical_channels = physicalChannelCount(channel_layout);
    second_ovs = second_oversampling;
    sampling_rate = 1.25E+9/dig_oversampling;
    validateSamplingRate(sampling_rate);
    notify_size = checkedNotifySize(segment_size, batch_size, physical_channels);
    segments_count = averages;
    iters_num = averages / batch_size;
    iters_done = 0;

    std::unique_ptr<dsp> processor_guard(new dsp(segment_size, batch_size, sampling_rate, second_oversampling, parsed_mode, channel_layout));
    processor = std::move(processor_guard);
    initializeBuffer(checkedBufferBytes(notify_size, 4));

    func = [this](int8_t *data) mutable
    {
        dsp &active_processor = requireProcessor();
        int stream_num = active_processor.compute(data);
        active_processor.waitInputCopy(stream_num);
    };
    test_input.resize(notify_size, 0);
}

Measurement::~Measurement()
{
    free();
}

void Measurement::free()
{
    const std::lock_guard lock(state_mutex);
    if (fifo_active)
    {
        try
        {
            stopFifo();
        }
        catch (...)
        {
        }
    }
    processor.reset();
    dig.reset();
    func = nullptr;
    fifo_active = false;
}

dsp &Measurement::requireProcessor()
{
    if (processor == nullptr)
        throw std::runtime_error("AverageFieldMeasurer has been freed or was not initialized");
    return *processor;
}

const dsp &Measurement::requireProcessor() const
{
    if (processor == nullptr)
        throw std::runtime_error("AverageFieldMeasurer has been freed or was not initialized");
    return *processor;
}

Digitizer &Measurement::requireDigitizer()
{
    if (dig == nullptr)
        throw std::runtime_error("measure requires a digitizer handle");
    return *dig;
}

void Measurement::reset()
{
    const std::lock_guard lock(state_mutex);
    resetOutput();
    requireProcessor().resetSubtractionTrace();
}

void Measurement::resetOutput()
{
    const std::lock_guard lock(state_mutex);
    if (acquisition_stats.reset_required && fifo_active)
        stopFifo();
    requireProcessor().resetOutput();
    iters_done = 0;
    output_invalid = false;
    acquisition_stats = {};
    acquisition_stats.fifo_starts = fifo_active ? 1 : 0;
}

void Measurement::initializeBuffer(size_t buffer_bytes)
{
    dsp &active_processor = requireProcessor();
    active_processor.createBuffer(buffer_bytes);
    if (dig != nullptr)
        dig->setBuffer(active_processor.getBuffer(), buffer_bytes);
}

size_t Measurement::getFifoBufferBytes()
{
    const std::lock_guard lock(state_mutex);
    requireProcessor();
    return requireDigitizer().getBufferSize();
}


void Measurement::setAmplitude(int ampl)
{
    const std::lock_guard lock(state_mutex);
    requireProcessor().setAmplitude(ampl);
}

/* Use frequency in GHz */
void Measurement::setIntermediateFrequency(float frequency)
{
    const std::lock_guard lock(state_mutex);
    int oversampling = static_cast<int>(std::round(1.25E+9 / sampling_rate));
    requireProcessor().setIntermediateFrequency(frequency, oversampling);
}

void Measurement::setCorrDowncovertCoeffs(float freq1, float freq2)
{
    const std::lock_guard lock(state_mutex);
    int oversampling = static_cast<int>(std::round(1.25E+9 / sampling_rate));
    requireProcessor().setCorrDowncovertCoeffs(freq1, freq2, oversampling * second_ovs);
}

void Measurement::setAveragesNumber(uint64_t averages)
{
    const std::lock_guard lock(state_mutex);
    requireProcessor();
    validateAverages(averages, batch_size);
    segments_count = averages;
    iters_num = averages / batch_size;
    iters_done = 0;
}

void Measurement::setCalibration(int line_num, float r, float phi, float offset_i, float offset_q)
{
    const std::lock_guard lock(state_mutex);
    if (line_num < 0 || line_num >= complex_fields)
        throw std::runtime_error((complex_fields == 1) ? "line_num must be 0 for channel_layout='one_complex'" : "line_num must be 0 or 1");
    requireProcessor().setDownConversionCalibrationParameters(line_num, r, phi, offset_i, offset_q);
}

void Measurement::setFirwin(float left_cutoff, float right_cutoff)
{
    const std::lock_guard lock(state_mutex);
    long sr = 0;
    if (dig != nullptr)
        sr = dig->getSamplingRate();
    else 
        sr = sampling_rate;
    int oversampling = static_cast<int>(std::round(1.25E+9f / sr));
    requireProcessor().setFirwin(left_cutoff, right_cutoff, oversampling);
}

void Measurement::setFirwin(const stdvec_c window)
{
    const std::lock_guard lock(state_mutex);
    validateSizeEquals(window.size(), segment_size, "firwin");
    requireProcessor().setFirwin(window);
}

void Measurement::measure()
{
    const std::lock_guard lock(state_mutex);
    measureBatches(getBatchesRemaining());
}

void Measurement::startFifo()
{
    const std::lock_guard lock(state_mutex);
    Digitizer &active_digitizer = requireDigitizer();
    requireProcessor();
    if (acquisition_stats.reset_required)
        throw std::runtime_error("Reset measurement outputs before restarting FIFO after an acquisition failure");
    if (fifo_active)
        return;
    if (notify_size > std::numeric_limits<uint32>::max())
        throw std::runtime_error("FIFO notification size exceeds the driver limit");
    active_digitizer.prepareFifo(static_cast<unsigned long>(notify_size));
    fifo_active = true;
    ++acquisition_stats.fifo_starts;
}

void Measurement::stopFifo()
{
    const std::lock_guard lock(state_mutex);
    requireProcessor();
    if (!fifo_active)
        return;
    Digitizer &active_digitizer = requireDigitizer();
    active_digitizer.stopFifo();
    fifo_active = false;
}

void Measurement::validateRequestedBatches(uint64_t batches) const
{
    requireProcessor();
    if (batches == 0)
        return;
    if (batches > getBatchesRemaining())
        throw std::runtime_error("requested batches exceed remaining measurement batches");
    if (batches > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error("requested batch count is too large");
}

void Measurement::measureBatches(uint64_t batches)
{
    const std::lock_guard lock(state_mutex);
    requireProcessor();
    validateRequestedBatches(batches);
    if (batches == 0)
        return;
    Digitizer &active_digitizer = requireDigitizer();
    const bool started_here = !fifo_active;
    if (acquisition_stats.reset_required)
        throw std::runtime_error("Reset measurement outputs before acquiring after an acquisition failure");
    const auto start = std::chrono::steady_clock::now();
    FifoProgress progress;
    try
    {
        if (started_here)
            startFifo();
        active_digitizer.launchFifo(static_cast<unsigned long>(notify_size), static_cast<int>(batches), func, progress);
        const auto fill = active_digitizer.sampleFifoFill();
        if (fill && (!acquisition_stats.max_sampled_fifo_fill_permille ||
                     *fill > *acquisition_stats.max_sampled_fifo_fill_permille))
            acquisition_stats.max_sampled_fifo_fill_permille = fill;
        if (started_here)
            stopFifo();
    }
    catch (...)
    {
        iters_done += progress.completed_batches;
        acquisition_stats.completed_batches += progress.completed_batches;
        acquisition_stats.last_stop_reason = progress.reason;
        if (progress.reason == FifoStopReason::None || progress.reason == FifoStopReason::Completed)
            acquisition_stats.last_stop_reason = FifoStopReason::Error;
        acquisition_stats.timeouts += progress.reason == FifoStopReason::Timeout;
        acquisition_stats.overruns += progress.reason == FifoStopReason::Overrun;
        acquisition_stats.reset_required = true;
        output_invalid = output_invalid || progress.processing_failed;
        if (fifo_active)
        {
            try
            {
                stopFifo();
            }
            catch (...)
            {
            }
        }
        acquisition_stats.acquisition_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        throw;
    }
    iters_done += progress.completed_batches;
    acquisition_stats.completed_batches += progress.completed_batches;
    acquisition_stats.last_stop_reason = progress.reason;
    acquisition_stats.acquisition_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

AcquisitionStats Measurement::getAcquisitionStats() const
{
    const std::lock_guard lock(state_mutex);
    requireProcessor();
    auto stats = acquisition_stats;
    stats.completed_segments = stats.completed_batches * batch_size;
    return stats;
}

void Measurement::measureTest()
{
    const std::lock_guard lock(state_mutex);
    measureTestBatches(getBatchesRemaining());
}

void Measurement::measureTestBatches(uint64_t batches)
{
    const std::lock_guard lock(state_mutex);
    dsp &active_processor = requireProcessor();
    validateRequestedBatches(batches);
    if (acquisition_stats.reset_required || output_invalid)
        throw std::runtime_error("Reset measurement outputs before adding test batches after a failure");
    int8_t *input = test_input_is_pinned ? active_processor.getBuffer() : test_input.data();
    for (uint64_t i = 0; i < batches; i++, ++iters_done)
    {
        output_invalid = true;
        func(input);
        output_invalid = false;
    }
}

void Measurement::setTestInput(const std::vector<int8_t> &input, bool pinned)
{
    const std::lock_guard lock(state_mutex);
    dsp &active_processor = requireProcessor();
    validateSizeEquals(input.size(), static_cast<size_t>(physical_channels) * segment_size, "test_input");
    if (pinned)
    {
        if (dig != nullptr)
            throw std::invalid_argument("Pinned test input requires the no-digitizer constructor");
        // The DMA callback normally waits for the input copy. Drain work here
        // before replacing the buffer even after a failed batch submission.
        active_processor.synchronize();
        int8_t *destination = active_processor.getBuffer();
        for (size_t i = 0; i < batch_size; ++i)
            destination = std::copy(input.begin(), input.end(), destination);
    }
    else
    {
        test_input = tile(input, batch_size);
    }
    test_input_is_pinned = pinned;
}

void Measurement::setCudaGraphReplay(bool enabled)
{
    const std::lock_guard lock(state_mutex);
    requireProcessor().setCudaGraphReplay(enabled);
}

bool Measurement::isCudaGraphReplayEnabled() const
{
    const std::lock_guard lock(state_mutex);
    return requireProcessor().isCudaGraphReplayEnabled();
}

corr_t Measurement::getG1Correlator()
{
    const std::lock_guard lock(state_mutex);
    dsp &active_processor = requireProcessor();
    int side = active_processor.getResampledTraceLength();
    auto corrs = active_processor.getG1Result();
    return makeCorrelationMatrix(corrs, side);
}

std::tuple<corr_t, corr_t, corr_t> Measurement::getG1OtherCorrelators()
{
    const std::lock_guard lock(state_mutex);
    dsp &active_processor = requireProcessor();
    int side = active_processor.getResampledTraceLength();
    auto [reordered_corrs, creation_corrs, annihilation_corrs] = active_processor.getG1OtherResults();

    return {
        makeCorrelationMatrix(reordered_corrs, side),
        makeCorrelationMatrix(creation_corrs, side),
        makeCorrelationMatrix(annihilation_corrs, side)
    };
}

stdvec_c Measurement::getG1CorrelatorFlat()
{
    const std::lock_guard lock(state_mutex);
    auto corrs = requireProcessor().getG1Result();
    return postprocess<tcf, output_complex_t>(corrs);
}

std::tuple<stdvec_c, stdvec_c, stdvec_c> Measurement::getG1OtherCorrelatorsFlat()
{
    const std::lock_guard lock(state_mutex);
    auto [reordered_corrs, creation_corrs, annihilation_corrs] = requireProcessor().getG1OtherResults();
    return {
        postprocess<tcf, output_complex_t>(reordered_corrs),
        postprocess<tcf, output_complex_t>(creation_corrs),
        postprocess<tcf, output_complex_t>(annihilation_corrs)
    };
}

void Measurement::readG1(output_complex_t* output)
{
    const std::lock_guard lock(state_mutex);
    requireProcessor().readG1(output, getIterationsDivisor());
}

void Measurement::readG1Other(output_complex_t* output)
{
    const std::lock_guard lock(state_mutex);
    requireProcessor().readG1Other(output, getIterationsDivisor());
}

std::pair<stdvec_c, stdvec_c> Measurement::getAverageField()
{
    const std::lock_guard lock(state_mutex);
    dsp &active_processor = requireProcessor();
    auto [afs1, afs2] = active_processor.getAverageField();
    output_complex_t X(getIterationsDivisor(), 0.f);

    for (size_t i = 0; i < afs1.size(); i++)
    {
        afs1[i] /= X;
    }
    for (size_t i = 0; i < afs2.size(); i++)
    {
        afs2[i] /= X;
    }
    return {afs1, afs2};
}

std::pair<std::complex<float>, std::complex<float>> Measurement::getS21()
{
    const std::lock_guard lock(state_mutex);
    auto [s21_1, s21_2] = requireProcessor().getS21();
    output_complex_t X(getIterationsDivisor(), 0.f);
    s21_1 /= X;
    s21_2 /= X;
    return {s21_1, s21_2};
}

stdvec_c Measurement::getCrossPower()
{
    const std::lock_guard lock(state_mutex);
    auto cross_power = requireProcessor().getCrossPower();
    return postprocess<tcf, std::complex<float>>(cross_power);
}

stdvec_c Measurement::getCrossSpectrum()
{
    const std::lock_guard lock(state_mutex);
    auto cross_spectrum = requireProcessor().getCrossSpectrum();
    return postprocess<tcf, std::complex<float>>(cross_spectrum);
}

void Measurement::setSubtractionTrace(std::vector<stdvec_c> trace)
{
    const std::lock_guard lock(state_mutex);
    validateSizeEquals(trace.size(), static_cast<size_t>(complex_fields), "subtraction_trace");
    dsp &active_processor = requireProcessor();
    const size_t expected_trace_size = static_cast<size_t>(active_processor.getResampledTotalLength());
    hostvec_c average[num_channels];
    for (int i = 0; i < complex_fields; i++)
    {
        validateSizeEquals(trace[i].size(), expected_trace_size, "subtraction_trace channel");
        average[i] = trace[i];
    }
    active_processor.setSubtractionTrace(average);
}

// Accepts one resampled-trace-length template per complex field and tiles it
// across the batch natively (the subtraction buffer layout is batch x trace).
// This is the fast path for Python callers: they pass (fields, R) instead of
// materializing (fields, R * batch) through per-element pybind conversion.
void Measurement::setSubtractionTraceTiled(std::vector<stdvec_c> traces)
{
    const std::lock_guard lock(state_mutex);
    validateSizeEquals(traces.size(), static_cast<size_t>(complex_fields), "subtraction_trace");
    dsp &active_processor = requireProcessor();
    const size_t trace_len = static_cast<size_t>(active_processor.getResampledTraceLength());
    hostvec_c average[num_channels];
    for (int i = 0; i < complex_fields; i++)
    {
        validateSizeEquals(traces[i].size(), trace_len, "subtraction_trace channel");
        average[i] = tile(traces[i], static_cast<size_t>(batch_size));
    }
    active_processor.setSubtractionTrace(average);
}

// returns newly received data and saved like average_data 
std::vector<stdvec_c> Measurement::getSubtractionData()
{
    const std::lock_guard lock(state_mutex);
    std::vector<stdvec_c> subtr_data;
    auto vec = requireProcessor().getCumulativeSubtrData();
    for (int i = 0; i < complex_fields; i++)
    {
        subtr_data.push_back(postprocess<tcf, std::complex<float>>(vec[i]));
    }
    
    return subtr_data;
}

// returns traces which were subtracted from data last time
std::vector<stdvec_c> Measurement::getSubtractionTrace()
{
    const std::lock_guard lock(state_mutex);
    std::vector<stdvec_c> subtraction_trace;
    requireProcessor().getSubtractionTrace(subtraction_trace);
    return subtraction_trace;
}

template <typename T, typename V>
std::vector<V> Measurement::postprocess(const thrust::host_vector<T> &data)
{
    std::vector<V> result(data.size());
    float divider = getIterationsDivisor();
    thrust::transform(data.cbegin(), data.cend(), result.begin(),
                      [divider](const T &x)
                      { return static_cast<V>(x / divider); });
    return result;
}

float Measurement::getIterationsDivisor() const
{
    if (output_invalid)
        throw std::runtime_error("A batch failed during processing. Reset measurement outputs before reading results");
    return (iters_done > 0) ? static_cast<float>(iters_done) : 1.f;
}

uint64_t Measurement::getBatchesRemaining() const
{
    const std::lock_guard lock(state_mutex);
    requireProcessor();
    return (iters_done < iters_num) ? (iters_num - iters_done) : 0;
}

corr_t Measurement::makeCorrelationMatrix(const hostvec_c &data, int side) const
{
    corr_t result(side, trace_t(side));
    tcf divisor(getIterationsDivisor(), 0.f);
    for (int t1 = 0; t1 < side; t1++)
    {
        for (int t2 = 0; t2 < side; t2++)
        {
            tcf value = data[t1 * side + t2] / divisor;
            result[t1][t2] = output_complex_t(value.real(), value.imag());
        }
    }
    return result;
}

template <template <typename, typename...> class Container, typename T, typename... Args>
thrust::host_vector<T> Measurement::tile(const Container<T, Args...> &data, size_t N)
{
    // data : vector to tile
    // N : how much to tile
    using iter_t = typename Container<T, Args...>::const_iterator;
    thrust::host_vector<T> tiled_data(data.size() * N);
    tiled_range<iter_t> tiled_iter(data.begin(), data.end(), N);
    thrust::copy(tiled_iter.begin(), tiled_iter.end(), tiled_data.begin());
    return tiled_data;
}
