//
// Created by andrei on 4/13/21.
//
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <limits>
#include <string>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/complex.h>
#include "measurement.cuh"

namespace py = pybind11;
using release_gil = py::call_guard<py::gil_scoped_release>;

using namespace pybind11::literals;

namespace
{
py::array_t<output_complex_t> lagArray(Measurement& m, bool second)
{
    py::array_t<output_complex_t> result(m.getResampledTraceLength());
    auto* data = result.mutable_data();
    {
        py::gil_scoped_release release;
        m.readLag(data, second);
    }
    return result;
}

py::array_t<output_complex_t> g2Array(Measurement& m)
{
    const int n = m.getG2ReadbackSide();
    py::array_t<output_complex_t> result({n, n});
    auto* data = result.mutable_data();
    {
        py::gil_scoped_release release;
        m.readG2(data);
    }
    return result;
}

void configureWelch(Measurement& m, WelchKind kind, py::object nperseg, py::object noverlap,
                    bool detrend, int start, py::object stopArg)
{
    const int length = m.getResampledTraceLength();
    const int stop = stopArg.is_none() ? length : stopArg.cast<int>();
    if (start < 0 || stop <= start || stop > length)
        throw py::value_error("Require 0 <= start < stop <= processed trace length");
    const int span = stop - start;
    const int defaultWidth = kind == WelchKind::CrossPower && span > 256 ? 256 : span;
    const int width = nperseg.is_none() ? defaultWidth : nperseg.cast<int>();
    const int overlap = noverlap.is_none() ? width / 2 : noverlap.cast<int>();
    py::gil_scoped_release release;
    m.configureWelch(kind, width, overlap, detrend, start, stop);
}

template<class T>
py::tuple welchArrays(Measurement& m)
{
    constexpr bool fields = std::is_same_v<T, std::complex<double>>;
    std::pair<double, std::vector<std::complex<double>>> result;
    {
        py::gil_scoped_release release;
        result = m.readWelch(fields ? WelchKind::Fields : WelchKind::CrossPower);
    }
    const auto n = static_cast<py::ssize_t>(result.second.size());
    py::array_t<double> freq(n);
    py::array_t<T> density(n);
    auto* bins = freq.mutable_data();
    auto* values = density.mutable_data();
    for (py::ssize_t i = 0; i < n; ++i)
    {
        bins[i] = (i - n/2) * (result.first / n);
        if constexpr (fields) values[i] = result.second[i];
        else values[i] = result.second[i].real();
    }
    return py::make_tuple(freq, density);
}

size_t shapeElementCount(const std::vector<py::ssize_t> &shape)
{
    size_t count = 1;
    for (py::ssize_t dim : shape)
    {
        if (dim < 0)
            throw std::runtime_error("array shape contains a negative dimension");
        const size_t dim_size = static_cast<size_t>(dim);
        if (dim_size != 0 && count > std::numeric_limits<size_t>::max() / dim_size)
            throw std::runtime_error("array shape is too large");
        count *= dim_size;
    }
    return count;
}

py::array_t<output_complex_t> makeComplexArray(const stdvec_c &values, std::vector<py::ssize_t> shape)
{
    if (shapeElementCount(shape) != values.size())
        throw std::runtime_error("internal error: array shape does not match result size");

    py::array_t<output_complex_t> array(shape);
    if (!values.empty())
        std::memcpy(array.mutable_data(), values.data(), values.size() * sizeof(output_complex_t));
    return array;
}

stdvec_c stackEqualLengthRows(const std::vector<stdvec_c> &rows, const char *name)
{
    if (rows.empty())
        return {};

    const size_t row_size = rows.front().size();
    stdvec_c stacked;
    stacked.reserve(row_size * rows.size());
    for (size_t row_idx = 0; row_idx < rows.size(); row_idx++)
    {
        if (rows[row_idx].size() != row_size)
            throw std::runtime_error(std::string(name) + " rows have inconsistent lengths");
        stacked.insert(stacked.end(), rows[row_idx].begin(), rows[row_idx].end());
    }
    return stacked;
}
}

PYBIND11_MODULE(AverageField, m)
{
    py::enum_<FifoStopReason>(m, "FifoStopReason")
        .value("NONE", FifoStopReason::None)
        .value("COMPLETED", FifoStopReason::Completed)
        .value("TIMEOUT", FifoStopReason::Timeout)
        .value("OVERRUN", FifoStopReason::Overrun)
        .value("END_OF_DATA", FifoStopReason::EndOfData)
        .value("ERROR", FifoStopReason::Error);

    py::class_<Measurement>(m, "AverageFieldMeasurer", py::module_local())
        .def(py::init<std::uintptr_t, uint64_t, uint64_t, int, std::string, std::string, uint64_t>(),
             "digitizer_handle"_a, "averages"_a, "batch"_a, "second_oversampling"_a, "result_mode"_a = "average_g1",
             "channel_layout"_a = "two_complex", "fifo_buffer_notifications"_a = 4,
             release_gil())
        .def(py::init<uint64_t, uint64_t, long, int, int, std::string, std::string>(),
             "averages"_a, "batch"_a, "segment"_a, "digitizer_oversampling"_a, "second_oversampling"_a, "result_mode"_a = "average_g1",
             "channel_layout"_a = "two_complex",
             release_gil())
        .def("set_calibration", &Measurement::setCalibration, release_gil())
        .def("set_firwin", py::overload_cast<float, float>(&Measurement::setFirwin), release_gil(), "Set rectangular window")
        .def("set_firwin", py::overload_cast<const stdvec_c>(&Measurement::setFirwin), release_gil(), "Set custom window")
        .def("measure", &Measurement::measure, release_gil())
        .def("start_fifo", &Measurement::startFifo, release_gil())
        .def("stop_fifo", &Measurement::stopFifo, release_gil())
        .def("is_fifo_active", &Measurement::isFifoActive, release_gil())
        .def("measure_batches", &Measurement::measureBatches, release_gil())
        .def("get_acquisition_stats", [](const Measurement &measurement)
        {
            AcquisitionStats stats;
            {
                py::gil_scoped_release release;
                stats = measurement.getAcquisitionStats();
            }
            return py::dict(
                "completed_batches"_a = stats.completed_batches,
                "completed_segments"_a = stats.completed_segments,
                "fifo_starts"_a = stats.fifo_starts,
                "timeouts"_a = stats.timeouts,
                "overruns"_a = stats.overruns,
                "acquisition_seconds"_a = stats.acquisition_seconds,
                "segments_per_second"_a = stats.acquisition_seconds > 0
                    ? stats.completed_segments / stats.acquisition_seconds : 0.0,
                "max_sampled_fifo_fill_permille"_a = stats.max_sampled_fifo_fill_permille,
                "last_stop_reason"_a = stats.last_stop_reason,
                "reset_required"_a = stats.reset_required);
        }, "FIFO statistics since output reset. Fill is sampled after successful chunks. "
           "Elapsed time covers acquisition calls and input copies. Getters synchronize GPU results.")
        .def("get_g1_tau_array", [](Measurement& m) { return lagArray(m, false); },
             "Mean conj(B[t])*A[t+k] over segments and valid origins, k >= 0.")
        .def("get_g2_tau_array", [](Measurement& m) { return lagArray(m, true); },
             "Mean P[t]*P[t+k], P=conj(A)*B, over segments and valid origins.")
        .def("get_g2_correlator_array", &g2Array, "Mean P[t1]*P[t2], P=conj(A)*B.")
        .def("get_g1_tau", [](Measurement& m) { return lagArray(m, false).attr("tolist")(); })
        .def("get_g2_tau", [](Measurement& m) { return lagArray(m, true).attr("tolist")(); })
        .def("get_g2_correlator", [](Measurement& m) { return g2Array(m).attr("tolist")(); })
        .def("get_g1_correlator", &Measurement::getG1Correlator, release_gil())
        .def("get_g1_other_correlators", &Measurement::getG1OtherCorrelators, release_gil())
        .def("get_g1_correlator_array", [](Measurement &measurement)
        {
            int side;
            {
                py::gil_scoped_release release;
                side = measurement.getG1ReadbackSide(false);
            }
            py::array_t<output_complex_t> result({side, side});
            auto* values = result.mutable_data();
            {
                py::gil_scoped_release release;
                measurement.readG1(values);
            }
            return result;
        })
        .def("get_g1_other_correlators_array", [](Measurement &measurement)
        {
            int side;
            {
                py::gil_scoped_release release;
                side = measurement.getG1ReadbackSide(true);
            }
            py::array_t<output_complex_t> result({3, side, side});
            auto* values = result.mutable_data();
            {
                py::gil_scoped_release release;
                measurement.readG1Other(values);
            }
            return result;
        })
        .def("get_average_field", &Measurement::getAverageField, release_gil())
        .def("get_average_field_array", [](Measurement &measurement)
        {
            std::pair<stdvec_c, stdvec_c> average;
            {
                py::gil_scoped_release release;
                average = measurement.getAverageField();
            }
            std::vector<stdvec_c> rows;
            rows.reserve(2);
            rows.push_back(std::move(average.first));
            if (!average.second.empty())
                rows.push_back(std::move(average.second));
            const py::ssize_t length = static_cast<py::ssize_t>(rows.empty() ? 0 : rows.front().size());
            return makeComplexArray(stackEqualLengthRows(rows, "average_field"), {static_cast<py::ssize_t>(rows.size()), length});
        })
        .def("get_s21", &Measurement::getS21, release_gil())
        .def("get_s21_array", [](Measurement &measurement)
        {
            std::pair<output_complex_t, output_complex_t> s21;
            int fields;
            {
                py::gil_scoped_release release;
                fields = measurement.getComplexFieldCount();
                s21 = measurement.getS21();
            }
            stdvec_c values{s21.first};
            if (fields == 2)
                values.push_back(s21.second);
            return makeComplexArray(values, {static_cast<py::ssize_t>(values.size())});
        })
        .def("configure_cross_power_welch", [](Measurement& m, py::object width, py::object overlap, bool detrend)
        {
            configureWelch(m, WelchKind::CrossPower, width, overlap, detrend, 0, py::none());
        }, "nperseg"_a = py::none(), "noverlap"_a = py::none(), "detrend"_a = true,
           "Enable per-trigger GPU Welch of cross-power before acquisition.")
        .def("get_cross_power_welch_psd", &welchArrays<double>,
             "Return frequencies (Hz) and cross-power PSD (mV^4/Hz).")
        .def("configure_field_welch", [](Measurement& m, py::object width, py::object overlap,
                                          bool detrend, int start, py::object stop)
        {
            configureWelch(m, WelchKind::Fields, width, overlap, detrend, start, stop);
        }, "nperseg"_a = py::none(), "noverlap"_a = py::none(), "detrend"_a = false,
           "start"_a = 0, "stop"_a = py::none(),
           "Enable GPU Welch field cross-spectrum on processed samples [start, stop). "
           "Defaults to the full selected interval and preserves the center line.")
        .def("get_field_welch_csd", &welchArrays<std::complex<double>>,
             "Return ascending baseband Hz and complex mean conj(FFT(A))*FFT(B) density (mV^2/Hz).")
        .def("get_cross_power", &Measurement::getCrossPower, release_gil())
        .def("get_cross_power_array", [](Measurement &measurement)
        {
            stdvec_c cross_power;
            {
                py::gil_scoped_release release;
                cross_power = measurement.getCrossPower();
            }
            return makeComplexArray(cross_power, {static_cast<py::ssize_t>(cross_power.size())});
        })
        .def("get_cross_spectrum", &Measurement::getCrossSpectrum, release_gil())
        .def("get_cross_spectrum_array", [](Measurement &measurement)
        {
            stdvec_c cross_spectrum;
            {
                py::gil_scoped_release release;
                cross_spectrum = measurement.getCrossSpectrum();
            }
            return makeComplexArray(cross_spectrum, {static_cast<py::ssize_t>(cross_spectrum.size())});
        })
        .def("set_corr_downconvert_freqs", &Measurement::setCorrDowncovertCoeffs, release_gil())
        .def("reset", &Measurement::reset, release_gil())
        .def("reset_output", &Measurement::resetOutput, release_gil())
        .def("free", &Measurement::free, release_gil())
        .def("measure_test", &Measurement::measureTest, release_gil())
        .def("measure_test_batches", &Measurement::measureTestBatches, release_gil())
        .def("set_test_input", &Measurement::setTestInput, py::arg("input"),
             py::arg("pinned") = false, release_gil())
        .def("set_cuda_graph_replay", &Measurement::setCudaGraphReplay, py::arg("enabled"),
             release_gil(), "Prepare or disable experimental CUDA Graph replay. Amplitude and calibration changes disable replay.")
        .def("is_cuda_graph_replay_enabled", &Measurement::isCudaGraphReplayEnabled, release_gil())
        .def("set_subtraction_trace", &Measurement::setSubtractionTrace, release_gil())
        .def("set_subtraction_trace_array", [](Measurement &measurement,
                                               py::array_t<output_complex_t, py::array::c_style | py::array::forcecast> traces)
        {
            if (traces.ndim() != 2)
                throw std::invalid_argument(
                    "subtraction trace array must have shape "
                    "(complex_field_count, resampled_trace_length)");
            const py::ssize_t fields = traces.shape(0);
            const py::ssize_t length = traces.shape(1);
            std::vector<stdvec_c> rows(static_cast<size_t>(fields));
            const output_complex_t *data = traces.data();
            for (py::ssize_t i = 0; i < fields; i++)
            {
                rows[static_cast<size_t>(i)].assign(
                    data + i * length, data + (i + 1) * length);
            }
            py::gil_scoped_release release;
            measurement.setSubtractionTraceTiled(std::move(rows));
        }, "Set per-segment subtraction traces from a (complex_field_count, resampled_trace_length) "
           "complex64 array; tiled across the batch natively")
        .def("get_subtraction_trace", &Measurement::getSubtractionTrace, release_gil())
        .def("get_subtraction_trace_array", [](Measurement &measurement)
        {
            std::vector<stdvec_c> traces;
            {
                py::gil_scoped_release release;
                traces = measurement.getSubtractionTrace();
            }
            const py::ssize_t length = static_cast<py::ssize_t>(traces.empty() ? 0 : traces.front().size());
            return makeComplexArray(stackEqualLengthRows(traces, "subtraction_trace"), {static_cast<py::ssize_t>(traces.size()), length});
        })
        .def("get_subtraction_data", &Measurement::getSubtractionData, release_gil())
        .def("get_subtraction_data_array", [](Measurement &measurement)
        {
            std::vector<stdvec_c> traces;
            {
                py::gil_scoped_release release;
                traces = measurement.getSubtractionData();
            }
            const py::ssize_t length = static_cast<py::ssize_t>(traces.empty() ? 0 : traces.front().size());
            return makeComplexArray(stackEqualLengthRows(traces, "subtraction_data"), {static_cast<py::ssize_t>(traces.size()), length});
        })
        .def("set_amplitude", &Measurement::setAmplitude, release_gil())
        .def("set_intermediate_frequency", &Measurement::setIntermediateFrequency, release_gil())
        .def("set_averages_number", &Measurement::setAveragesNumber, release_gil())
        .def("get_total_length", &Measurement::getTotalLength, release_gil())
        .def("get_trace_length", &Measurement::getTraceLength, release_gil())
        .def("get_resampled_trace_length", &Measurement::getResampledTraceLength, release_gil())
        .def("get_result_mode", &Measurement::getResultMode, release_gil())
        .def("get_channel_layout", &Measurement::getChannelLayout, release_gil())
        .def("get_complex_field_count", &Measurement::getComplexFieldCount, release_gil())
        .def("get_physical_channel_count", &Measurement::getPhysicalChannelCount, release_gil())
        .def("get_batches_total", &Measurement::getBatchesTotal, release_gil())
        .def("get_batches_done", &Measurement::getBatchesDone, release_gil())
        .def("get_batches_remaining", &Measurement::getBatchesRemaining, release_gil())
        .def("get_averages_total", &Measurement::getAveragesTotal, release_gil())
        .def("get_averages_done", &Measurement::getAveragesDone, release_gil())
        .def("get_out_size", &Measurement::getOutSize, release_gil())
        .def("get_notify_size", &Measurement::getNotifySize, release_gil())
        .def("get_fifo_buffer_bytes", &Measurement::getFifoBufferBytes, release_gil(),
             "Return the digitizer's page-locked FIFO capacity in bytes.");
}
