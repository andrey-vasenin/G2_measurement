#ifndef DSP_FUNCTORS_CUH
#define DSP_FUNCTORS_CUH

#include "dsp.cuh"

struct calibration_functor
{
    const float a_qi, a_qq;
    const float c_i, c_q;

    calibration_functor(float _a_qi, float _a_qq,
                        float _c_i, float _c_q) : a_qi{_a_qi}, a_qq{_a_qq},
                                                  c_i{_c_i}, c_q{_c_q}
    {
    }

    __device__ inline tcf operator()(float xr, float xi) const
    {
        return {xr + c_i, a_qi * xr + a_qq * xi + c_q};
    }
};


struct millivolts_functor
{
    const float scale;
    calibration_functor left, right;

    millivolts_functor(float s, calibration_functor left, calibration_functor right)
        : scale(s), left(left), right(right) {}

    __device__ inline void operator()(const char4 &b, tcf &d1, tcf &d2)
    {
        d1 = left(__fmul_rn(static_cast<float>(b.x), scale), __fmul_rn(static_cast<float>(b.y), scale));
        d2 = right(__fmul_rn(static_cast<float>(b.z), scale), __fmul_rn(static_cast<float>(b.w), scale));
    }
};

struct millivolts_one_functor
{
    const float scale;
    calibration_functor calibration;

    millivolts_one_functor(float s, calibration_functor calibration)
        : scale(s), calibration(calibration) {}

    __device__ inline void operator()(const char2 &b, tcf &d)
    {
        d = calibration(__fmul_rn(static_cast<float>(b.x), scale), __fmul_rn(static_cast<float>(b.y), scale));
    }
};

struct field_functor
{
    __device__ inline void operator()(const tcf &x, const tcf &y, tcf &z)
    {
        z += x - y;
    }
};

struct power_functor
{
    __device__ inline void operator()(const tcf &x, const tcf &y, float &z)
    {
        z += thrust::norm(x) - thrust::norm(y);
    }
};

struct corr_functor
{
    __device__ inline void operator()(const tcf &x, const tcf &y, tcf &z)
    {
        z += x * y;
    }
};

struct cross_corr_accum_functor
{
    __device__ inline void operator()(const tcf& x, const tcf& y, tcf& z)
    {
        z += thrust::conj(x) * y;
    }
};

struct cross_power_functor
{   

    __device__ inline tcf operator()(const tcf &x, const tcf &y)
    {
        return thrust::conj(x) * y;
    }
};

struct downconv_functor
{
    __device__ inline
        tcf
        operator()(const tcf &x, const tcf &y)
    {
        return x * y;
    }
};

struct taper_functor
{
    __device__ inline
        tcf
        operator()(const tcf &data, const float &taper)
    {
        return data * taper;
    }
};

#endif // !DSP_FUNCTORS_CUH
