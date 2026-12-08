//
// Created by andrei on 3/26/21.
//

#ifndef CPPMEASUREMENT_DIGITIZER_H
#define CPPMEASUREMENT_DIGITIZER_H

#include <optional>
#include <functional>
#include <ostream>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "dlltyp.h"
#include "regs.h"
#include "dsp.cuh"

typedef std::function<void(int8_t *)> proc_t;

enum class FifoStopReason { None, Completed, Timeout, Overrun, EndOfData, Error };

struct FifoProgress
{
    int completed_batches = 0;
    FifoStopReason reason = FifoStopReason::None;
    bool processing_failed = false;
};

class Digitizer
{
    drv_handle handle;
    int32 slot;
    int8_t *buffer;
    size_t buffersize;
    char errortext[ERRORTEXTLEN];
    bool created_here = false;

    void loadProperties();
    void checkDriverResult(uint32 result);

public:
    /* Constructors */
    Digitizer(void *h);

    Digitizer(const char *addr);

    ~Digitizer();

    /* Getters */
    bool ownsHandle() const;

    int32 getSlotNumber();

    size_t getBufferSize();

    size_t getMemsize();

    int8_t *getBuffer();

    size_t getSegmentSize();

    int getSegmentsNumber();

    void *getHandle();

    /* Setters */
    void setBuffer(int8_t *buf, size_t buffersize);

    /* Setup */
    void setupChannels(const int *channels, const int *amplitudes, int size);

    void antialiasing(bool flag);

    void setDelay(int delay);

    void setSamplingRate(int samplerate);

    int getSamplingRate();

    void setTimeout(int milliseconds);

    void handleError();

    void setExt0TriggerOnPositiveEdge(int32 voltageThreshold);

    void autoTrigger();

    /* Mode setters */
    void setupMultRecFifoMode(int32 segmentsize, int32 pretrigger, int segments);

    void setSegmentSize(int32 segmentsize);

    void setupSingleRecFifoMode(int32 pretrigger);

    /* Measurers */
    void prepareFifo(uint32 notifysize);

    void stopFifo();

    void launchFifo(uint32 notifysize, int n, const proc_t &processor, FifoProgress &progress);

    std::optional<int> sampleFifoFill();

    /* Control */
    void stopCard();

    /* Operators */
    friend std::ostream &operator<<(std::ostream &out, const Digitizer &dig)
    {
        return out << "digitizer in PXIe slot #" << dig.slot;
    };

    int64_t getTriggerCounter();
};

#endif // CPPMEASUREMENT_DIGITIZER_H
