//
// Created by andrei on 4/13/21.
//
#ifndef SPECTRUMEXTENSION_MEASUREMENT_H
#define SPECTRUMEXTENSION_MEASUREMENT_H

#include <vector>
#include <memory>
#include <mutex>
#include <string>
#include <cstdint>
#include <tuple>
#include "digitizer.h"
#include "dsp.cuh"
#include "pinned_allocator.cuh"

// namespace py = pybind11;

using output_complex_t = std::complex<float>;
using trace_t = std::vector<output_complex_t>;
using corr_t = std::vector<trace_t>;

struct AcquisitionStats
{
    uint64_t completed_batches = 0;
    uint64_t completed_segments = 0;
    uint64_t fifo_starts = 0;
    uint64_t timeouts = 0;
    uint64_t overruns = 0;
    double acquisition_seconds = 0.0;
    std::optional<int> max_sampled_fifo_fill_permille;
    FifoStopReason last_stop_reason = FifoStopReason::None;
    bool reset_required = false;
};

class Measurement
{
private:
    mutable std::recursive_mutex state_mutex;
    std::unique_ptr<Digitizer> dig;
    std::unique_ptr<dsp> processor;
    size_t segment_size = 0;
    uint64_t segments_count = 0;
    uint64_t batch_size = 0;
    size_t notify_size = 0;
    uint64_t iters_num = 0;
    uint64_t iters_done = 0;
    double sampling_rate = 0.0;
    ChannelLayout channel_layout = ChannelLayout::TwoComplexFields;
    int complex_fields = 2;
    int physical_channels = 4;
    bool fifo_active = false;
    bool output_invalid = false;
    AcquisitionStats acquisition_stats;

    int second_ovs = 1;

    thrust::host_vector<int8_t> test_input;
    bool test_input_is_pinned = false;

    proc_t func;

    dsp &requireProcessor();
    const dsp &requireProcessor() const;
    Digitizer &requireDigitizer();
    Measurement(std::unique_ptr<Digitizer> dig_, uint64_t averages, uint64_t batch,
                int second_oversampling, const std::string &result_mode,
                const std::string &channel_layout, uint64_t fifo_buffer_notifications);

public:
    Measurement(std::uintptr_t dig_handle, uint64_t averages, uint64_t batch,
                int second_oversampling, const std::string &result_mode = "average_g1",
                const std::string &channel_layout = "two_complex", uint64_t fifo_buffer_notifications = 4);

    Measurement(Digitizer *dig_, uint64_t averages, uint64_t batch,
                int second_oversampling, const std::string &result_mode = "average_g1",
                const std::string &channel_layout = "two_complex", uint64_t fifo_buffer_notifications = 4);

    Measurement(uint64_t averages, uint64_t batch, long segment, int dig_oversampling,
                int second_oversampling, const std::string &result_mode = "average_g1",
                const std::string &channel_layout = "two_complex");
    
    void setDigParameters();
                
    void setAmplitude(int ampl);

    void setAveragesNumber(uint64_t averages);

    ~Measurement();

    void reset();

    void resetOutput();

    void free();

    void setCalibration(int line_num, float r, float phi, float offset_i, float offset_q);

    void setFirwin(float left_cutoff, float right_cutoff);
    void setFirwin(const stdvec_c window);

    void setIntermediateFrequency(float frequency);

    void setCorrDowncovertCoeffs(float freq1, float freq2);

    void measure();

    void startFifo();

    void stopFifo();

    bool isFifoActive() const
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor(); return fifo_active;
    }

    void measureBatches(uint64_t batches);

    AcquisitionStats getAcquisitionStats() const;

    void measureTest();

    void measureTestBatches(uint64_t batches);

    void setTestInput(const std::vector<int8_t> &input, bool pinned = false);
    void setCudaGraphReplay(bool enabled);
    bool isCudaGraphReplayEnabled() const;

    corr_t getG1Correlator();

    std::tuple<corr_t, corr_t, corr_t> getG1OtherCorrelators();

    stdvec_c getG1CorrelatorFlat();

    std::tuple<stdvec_c, stdvec_c, stdvec_c> getG1OtherCorrelatorsFlat();
    int getG2ReadbackSide()
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor().requireG2Matrix();
        return requireProcessor().getResampledTraceLength();
    }
    void readG2(output_complex_t* output)
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor().readG2(output, getIterationsDivisor());
    }
    void readLag(output_complex_t* output, bool second)
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor().readLag(output, getIterationsDivisor(), second);
    }
    void readG1(output_complex_t* output);
    void readG1Other(output_complex_t* output);
    int getG1ReadbackSide(bool other) const
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getG1ReadbackSide(other);
    }

    std::pair<stdvec_c, stdvec_c> getAverageField();

    std::pair<std::complex<float>, std::complex<float>> getS21();

    stdvec_c getCrossPower();

    void configureWelch(WelchKind kind, int width, int overlap, bool detrend, int start, int stop)
    {
        const std::lock_guard lock(state_mutex);
        if (iters_done || output_invalid || fifo_active)
            throw std::runtime_error("Configure Welch before acquisition or after stopping and resetting outputs");
        requireProcessor().configureWelch(kind, width, overlap, detrend, start, stop);
    }

    std::pair<double, std::vector<std::complex<double>>> readWelch(WelchKind kind)
    {
        const std::lock_guard lock(state_mutex);
        if (output_invalid)
            throw std::runtime_error("Reset measurement outputs after a failed batch");
        const double fs = sampling_rate / second_ovs;
        return {fs, requireProcessor().readWelch(kind, double(iters_done) * batch_size, fs)};
    }

    stdvec_c getCrossSpectrum();

    std::vector<stdvec_c> getSubtractionData();

    void setSubtractionTrace(std::vector<stdvec_c> trace);

    void setSubtractionTraceTiled(std::vector<stdvec_c> traces);

    std::vector<stdvec_c> getSubtractionTrace();

    int getTotalLength()
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getTotalLength();
    }

    int getTraceLength()
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getTraceLength();
    }

    int getResampledTraceLength()
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getResampledTraceLength();
    }

    int getOutSize()
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getOutSize();
    }

    size_t getNotifySize()
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor(); return notify_size;
    }

    size_t getFifoBufferBytes();

    std::string getResultMode() const
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getResultModeName();
    }

    std::string getChannelLayout() const
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getChannelLayoutName();
    }

    int getComplexFieldCount() const
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getComplexFieldCount();
    }

    int getPhysicalChannelCount() const
    {
        const std::lock_guard lock(state_mutex);
        return requireProcessor().getPhysicalChannelCount();
    }

    uint64_t getBatchesTotal() const
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor(); return iters_num;
    }

    uint64_t getBatchesDone() const
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor(); return iters_done;
    }

    uint64_t getBatchesRemaining() const;

    uint64_t getAveragesTotal() const
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor(); return segments_count;
    }

    uint64_t getAveragesDone() const
    {
        const std::lock_guard lock(state_mutex);
        requireProcessor(); return iters_done * batch_size;
    }

protected:
    void initializeBuffer(size_t buffer_bytes);

    void validateRequestedBatches(uint64_t batches) const;

    float getIterationsDivisor() const;

    corr_t makeCorrelationMatrix(const hostvec_c &data, int side) const;

    template <typename T, typename V>
    std::vector<V> postprocess(const thrust::host_vector<T> &data);

    template <template <typename, typename...> class Container, typename T, typename... Args>
    thrust::host_vector<T> tile(const Container<T, Args...> &data, size_t N);
};

#endif // SPECTRUMEXTENSION_MEASUREMENT_H
