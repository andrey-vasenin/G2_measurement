//
// Created by andrei on 3/26/21.
//

#include <stdexcept>
#include <iostream>
#include <functional>
#include <vector>
#include "digitizer.h"
#include "dlltyp.h"
#include "regs.h"
#include "spcerr.h"
#include "spcm_drv.h"
#include <thrust/host_vector.h>
#include <thrust/complex.h>
#include <numeric>

// Open the digitizer by passing the address, i.e. "/dev/spcm0/"
Digitizer::Digitizer(const char *addr)
{
    handle = spcm_hOpen(addr);
    if (!handle)
    {
        throw std::runtime_error("Digitizer can not be imported");
    }
    created_here = true;
    this->loadProperties();
}

// Open the digitizer by passing its handle
Digitizer::Digitizer(void *h)
{
    created_here = false;
    handle = h;
    this->loadProperties();
}

// Digitizer destructor
Digitizer::~Digitizer()
{
    if (created_here && handle != nullptr)
    {
        spcm_vClose(handle);
        handle = nullptr;
    }
}

bool Digitizer::ownsHandle() const
{
    return created_here;
}

// private method to use with initializer
void Digitizer::loadProperties()
{
    // spcm_dwGetParam_i32(handle, SPC_PXIHWSLOTNO, &slot);
    this->handleError();
}

// returns the digitizer's slot number in the PXIe chassis
int32 Digitizer::getSlotNumber()
{
    return slot;
}

// returns the number of samples per segment
size_t Digitizer::getSegmentSize()
{
    long segmentSize;
    spcm_dwGetParam_i32(handle, SPC_SEGMENTSIZE, &segmentSize);
    return static_cast<size_t>(segmentSize);
}

// returns the total number of segments to measure
int Digitizer::getSegmentsNumber()
{
    long segmentsCount;
    spcm_dwGetParam_i32(handle, SPC_LOOPS, &segmentsCount);
    return static_cast<int>(segmentsCount);
}

void *Digitizer::getHandle()
{
    return handle;
}

void Digitizer::setDelay(int delay)
{
    spcm_dwSetParam_i32(handle, SPC_TRIG_DELAY, delay);
}

void Digitizer::setSamplingRate(int samplerate)
{
    spcm_dwSetParam_i32(handle, SPC_SAMPLERATE, samplerate);
}

int Digitizer::getSamplingRate()
{
    long samplerate = 0;
    spcm_dwGetParam_i32(handle, SPC_SAMPLERATE, &samplerate);
    return static_cast<int>(samplerate);
}

void Digitizer::setTimeout(int milliseconds)
{
    spcm_dwSetParam_i32(handle, SPC_TIMEOUT, milliseconds);
}

// sets ADC channels and their amplitudes
void Digitizer::setupChannels(const int *channels, const int *amplitudes, int size)
{
    int32 mask = 0;
    for (int i = 0; i < size; i++)
    {
        mask += 1 << channels[i];
        int32 amp_register = SPC_AMP0 + 100 * channels[i];
        spcm_dwSetParam_i32(handle, amp_register, amplitudes[i]);
    }
    spcm_dwSetParam_i32(handle, SPC_CHENABLE, mask);
    this->handleError();
}

// Switches the input filter with 350 MHz that prevents aliasing
void Digitizer::antialiasing(bool flag)
{
    spcm_dwSetParam_i32(handle, SPC_FILTER0, (int32)flag);
    this->handleError();
}

// Sets the Multiple Recording Mode
void Digitizer::setupMultRecFifoMode(int32 segmentsize, int32 pretrigger, int segments)
{
    spcm_dwSetParam_i32(handle, SPC_CARDMODE, SPC_REC_FIFO_MULTI);
    spcm_dwSetParam_i32(handle, SPC_SEGMENTSIZE, segmentsize);
    spcm_dwSetParam_i32(handle, SPC_POSTTRIGGER, segmentsize - pretrigger);
    spcm_dwSetParam_i32(handle, SPC_LOOPS, segments);
    this->handleError();
}

void Digitizer::setSegmentSize(int32 segmentsize)
{
    spcm_dwSetParam_i32(handle, SPC_SEGMENTSIZE, segmentsize);
}

void::Digitizer::setupSingleRecFifoMode(int32 pretrigger)
{
    spcm_dwSetParam_i32(handle, SPC_CARDMODE, SPC_REC_FIFO_SINGLE);
    spcm_dwSetParam_i32(handle, SPC_PRETRIGGER, pretrigger);
}

// Sets the digitizer to trigger on a positive edge at EXT0 port
void Digitizer::setExt0TriggerOnPositiveEdge(int32 voltageThreshold)
{
    spcm_dwSetParam_i32(handle, SPC_TRIG_ORMASK, SPC_TMASK_EXT0);
    spcm_dwSetParam_i32(handle, SPC_TRIG_EXT0_MODE, SPC_TM_POS);
    spcm_dwSetParam_i32(handle, SPC_TRIG_EXT0_LEVEL0, voltageThreshold);
    this->handleError();
}

void Digitizer::autoTrigger()
{
    spcm_dwSetParam_i32(handle, SPC_TRIG_ORMASK, SPC_TMASK_SOFTWARE);
}

void Digitizer::setBuffer(int8_t *buf, size_t bufsize)
{
    buffer = buf;
    buffersize = bufsize;
}

// returns a pointer to a host buffer
int8_t *Digitizer::getBuffer()
{
    return buffer;
}

// returns the size of a host buffer
size_t Digitizer::getBufferSize()
{
    return buffersize;
}

size_t Digitizer::getMemsize()
{
    int64_t memsize;
    spcm_dwGetParam_i64(handle, SPC_PCIMEMSIZE, &memsize);
    return static_cast<size_t>(memsize);
}

void Digitizer::prepareFifo(uint32 notifysize)
{
    checkDriverResult(spcm_dwDefTransfer_i64(handle, SPCM_BUF_DATA, SPCM_DIR_CARDTOPC,
                                            notifysize, buffer, 0, buffersize));
    try
    {
        checkDriverResult(spcm_dwSetParam_i32(handle, SPC_M2CMD,
                          M2CMD_CARD_START | M2CMD_CARD_ENABLETRIGGER | M2CMD_DATA_STARTDMA));
    }
    catch (...)
    {
        try
        {
            stopFifo();
        }
        catch (...)
        {
        }
        throw;
    }
}

void Digitizer::launchFifo(uint32 notifysize, int n, const proc_t &processor, FifoProgress &progress)
{
    // WAITDMA can succeed while the card status already reports an overrun.
    const auto checkStatus = [&]
    {
        int32 status = 0;
        checkDriverResult(spcm_dwGetParam_i32(handle, SPC_M2STATUS, &status));
        if (status & M2STAT_DATA_OVERRUN)
        {
            progress.reason = FifoStopReason::Overrun;
            throw std::runtime_error("Spectrum FIFO overrun reported in card status");
        }
        if (status & M2STAT_DATA_ERROR)
            throw std::runtime_error("Spectrum DMA error reported in card status");
        return status;
    };
    checkStatus();
    while (progress.completed_batches < n)
    {
        const auto status = spcm_dwSetParam_i32(handle, SPC_M2CMD, M2CMD_DATA_WAITDMA);
        if (status == ERR_TIMEOUT)
            progress.reason = FifoStopReason::Timeout;
        else if (status == ERR_FIFOHWOVERRUN)
            progress.reason = FifoStopReason::Overrun;
        else if (status == ERR_FIFOFINISHED)
            progress.reason = FifoStopReason::EndOfData;
        checkDriverResult(status);

        int64 avail_bytes = 0;
        checkDriverResult(spcm_dwGetParam_i64(handle, SPC_DATA_AVAIL_USER_LEN, &avail_bytes));
        if (avail_bytes < notifysize)
        {
            if (checkStatus() & M2STAT_DATA_END)
            {
                progress.reason = FifoStopReason::EndOfData;
                throw std::runtime_error("Spectrum FIFO ended before the requested batches completed");
            }
            continue;
        }

        int64 shift = 0;
        checkDriverResult(spcm_dwGetParam_i64(handle, SPC_DATA_AVAIL_USER_POS, &shift));
        if (shift < 0 || static_cast<uint64_t>(shift) > buffersize - notifysize)
            throw std::runtime_error("Invalid FIFO DMA buffer position");
        progress.processing_failed = true;
        processor(buffer + shift);
        progress.processing_failed = false;
        // The batch belongs to the accumulators even if releasing the DMA region fails.
        ++progress.completed_batches;
        checkDriverResult(spcm_dwSetParam_i64(handle, SPC_DATA_AVAIL_CARD_LEN, notifysize));
    }
    checkStatus();
    progress.reason = FifoStopReason::Completed;
}

std::optional<int> Digitizer::sampleFifoFill()
{
    int32 fill = 0;
    if (spcm_dwGetParam_i32(handle, SPC_FILLSIZEPROMILLE, &fill) == ERR_OK)
        return fill;
    spcm_dwGetErrorInfo_i32(handle, nullptr, nullptr, errortext);
    return std::nullopt;
}

void Digitizer::stopFifo()
{
    checkDriverResult(spcm_dwSetParam_i32(handle, SPC_M2CMD, M2CMD_CARD_STOP | M2CMD_DATA_STOPDMA));
    checkDriverResult(spcm_dwInvalidateBuf(handle, SPCM_BUF_DATA));
}

void Digitizer::checkDriverResult(uint32 result)
{
    if (result == ERR_OK)
        return;
    errortext[0] = '\0';
    spcm_dwGetErrorInfo_i32(handle, nullptr, nullptr, errortext);
    throw std::runtime_error("Spectrum error " + std::to_string(result) + ": " + errortext);
}

void Digitizer::handleError()
{
    auto err = spcm_dwGetErrorInfo_i32(handle, NULL, NULL, errortext);
    if (err != ERR_OK)
        throw std::runtime_error(errortext);
}

void Digitizer::stopCard()
{
    spcm_dwSetParam_i32(handle, SPC_M2CMD, M2CMD_CARD_STOP);
    this->handleError();
}

int64_t Digitizer::getTriggerCounter()
{
    int64_t trigcount;
    spcm_dwGetParam_i64(handle, SPC_TRIGGERCOUNTER, &trigcount);
    return trigcount;
}
