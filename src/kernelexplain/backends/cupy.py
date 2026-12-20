"""Fused CuPy CUDA kernels for kernelexplain.

Eliminates multi-pass VRAM traffic and Python launch overhead on GPU for:
- Exact closed-form RBF Integrated Gradients (single-pass native CUDA ``erfcx``)
- Rational Quadratic & Matérn 1D Gauss-Legendre Integrated Gradients (register-fused)
- Laplacian (L1) DeepLIFT (zero 3D-tensor allocation)
"""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import cupy as cp
import numpy as np


@contextmanager
def cupy_tf32_scope(tf32: bool):
    """Temporarily apply CuPy's float32 cuBLAS compute type (FP32 vs TF32) and restore it."""
    try:
        linalg = cp._core._routines_linalg
        prev = cp._core.get_compute_type(np.float32)
        wanted = linalg.COMPUTE_TYPE_TF32 if tf32 else linalg.COMPUTE_TYPE_DEFAULT
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cp._core.set_compute_type(np.float32, wanted)
        try:
            yield
        finally:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cp._core.set_compute_type(np.float32, prev)
    except AttributeError:
        yield

_RBF_IG_KERNEL_SRC = r"""
extern "C" __global__
void rbf_ig_weights_kernel(
    const double gamma,
    const double scale,
    const double* __restrict__ a_vec,
    const double* __restrict__ b_mat,
    const double* __restrict__ c_mat,
    const double* __restrict__ k_r,
    const double* __restrict__ k_x,
    double* __restrict__ w0,
    double* __restrict__ w1,
    const int n_b,
    const int n_sv
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const long long total = (long long)n_b * (long long)n_sv;
    if (idx >= total) return;

    const int b = (int)(idx / (long long)n_sv);
    const double a_b = a_vec[b];
    if (a_b <= 1e-24) {
        w0[idx] = 0.0;
        w1[idx] = 0.0;
        return;
    }

    const double coef = -2.0 * gamma * scale;
    const double inv_scale = 1.0 / scale;
    const double ga = gamma * a_b;
    const double b_ij = b_mat[idx];
    const double kr = k_r[idx] * inv_scale;

    if (ga < 1e-7) {
        const double u = gamma * b_ij;
        double p1, p2, p3, p4;
        if (fabs(u) < 1e-3) {
            const double u2 = u * u;
            const double u3 = u2 * u;
            p1 = 1.0 - 0.5 * u + u2 / 6.0 - u3 / 24.0;
            p2 = 0.5 - u / 3.0 + u2 / 8.0 - u3 / 30.0;
            p3 = 1.0 / 3.0 - 0.25 * u + u2 / 10.0 - u3 / 36.0;
            p4 = 0.25 - 0.2 * u + u2 / 12.0 - u3 / 42.0;
        } else {
            double uc = u;
            if (uc > 500.0) uc = 500.0;
            else if (uc < -500.0) uc = -500.0;
            const double eu = exp(-uc);
            p1 = -expm1(-uc) / u;
            p2 = (p1 - eu) / u;
            p3 = (2.0 * p2 - eu) / u;
            p4 = (3.0 * p3 - eu) / u;
        }
        w0[idx] = coef * (kr * (p1 - ga * p3));
        w1[idx] = coef * (kr * (p2 - ga * p4));
        return;
    }

    const double kx = k_x[idx] * inv_scale;
    const double s_ga = sqrt(ga);
    const double mu = b_ij / (2.0 * a_b);
    const double z0 = s_ga * mu;
    const double z1 = s_ga * (1.0 + mu);

    const double ez0 = erfcx(fabs(z0));
    const double ez1 = erfcx(fabs(z1));

    double val;
    if (z0 >= 0.0) {
        val = kr * ez0 - kx * ez1;
    } else if (z1 <= 0.0) {
        val = kx * ez1 - kr * ez0;
    } else {
        double kappa = c_mat[idx] - (b_ij * b_ij) / (4.0 * a_b);
        if (kappa < 0.0) kappa = 0.0;
        val = 2.0 * exp(-gamma * kappa) - kr * ez0 - kx * ez1;
    }

    const double SQRT_PI_HALF = 0.88622692545275801364908374167057;
    const double i0 = (SQRT_PI_HALF / s_ga) * val;
    const double i1 = (kr - kx) / (2.0 * ga) - mu * i0;
    w0[idx] = coef * i0;
    w1[idx] = coef * i1;
}
"""

_RBF_IG_KERNEL_F32_SRC = r"""
extern "C" __global__
void rbf_ig_weights_kernel_f32(
    const double gamma_d,
    const double scale_d,
    const float* __restrict__ a_vec,
    const float* __restrict__ b_mat,
    const float* __restrict__ c_mat,
    const float* __restrict__ k_r,
    const float* __restrict__ k_x,
    float* __restrict__ w0,
    float* __restrict__ w1,
    const int n_b,
    const int n_sv
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const long long total = (long long)n_b * (long long)n_sv;
    if (idx >= total) return;

    const int b = (int)(idx / (long long)n_sv);
    const float a_f = a_vec[b];
    if (a_f <= 1e-24f) {
        w0[idx] = 0.0f;
        w1[idx] = 0.0f;
        return;
    }

    const float gamma = (float)gamma_d;
    const float scale = (float)scale_d;
    const float coef = -2.0f * gamma * scale;
    const float inv_scale = 1.0f / scale;
    const float ga = gamma * a_f;
    const float b_f = b_mat[idx];
    const float kr = k_r[idx] * inv_scale;

    // Small-perturbation fallback in double registers to avoid fp32 cancellation
    if (ga < 1e-3f) {
        const double a_b = (double)a_f;
        const double ga_d = gamma_d * a_b;
        const double u = gamma_d * (double)b_f;
        const double kr_d = (double)k_r[idx] / scale_d;
        const double coef_d = -2.0 * gamma_d * scale_d;
        double p1, p2, p3, p4;
        if (fabs(u) < 1e-3) {
            const double u2 = u * u;
            const double u3 = u2 * u;
            p1 = 1.0 - 0.5 * u + u2 / 6.0 - u3 / 24.0;
            p2 = 0.5 - u / 3.0 + u2 / 8.0 - u3 / 30.0;
            p3 = 1.0 / 3.0 - 0.25 * u + u2 / 10.0 - u3 / 36.0;
            p4 = 0.25 - 0.2 * u + u2 / 12.0 - u3 / 42.0;
        } else {
            double uc = u;
            if (uc > 500.0) uc = 500.0;
            else if (uc < -500.0) uc = -500.0;
            const double eu = exp(-uc);
            p1 = -expm1(-uc) / u;
            p2 = (p1 - eu) / u;
            p3 = (2.0 * p2 - eu) / u;
            p4 = (3.0 * p3 - eu) / u;
        }
        w0[idx] = (float)(coef_d * (kr_d * (p1 - ga_d * p3)));
        w1[idx] = (float)(coef_d * (kr_d * (p2 - ga_d * p4)));
        return;
    }

    const float kx = k_x[idx] * inv_scale;
    const float s_ga = sqrtf(ga);
    const float mu = b_f / (2.0f * a_f);
    const float z0 = s_ga * mu;
    const float z1 = s_ga * (1.0f + mu);

    const float ez0 = erfcxf(fabsf(z0));
    const float ez1 = erfcxf(fabsf(z1));

    float val;
    if (z0 >= 0.0f) {
        val = kr * ez0 - kx * ez1;
    } else if (z1 <= 0.0f) {
        val = kx * ez1 - kr * ez0;
    } else {
        double kappa = (double)c_mat[idx] - ((double)b_f * (double)b_f) / (4.0 * (double)a_f);
        if (kappa < 0.0) kappa = 0.0;
        val = 2.0f * expf(-(float)(gamma_d * kappa)) - kr * ez0 - kx * ez1;
    }

    const float SQRT_PI_HALF = 0.886226925f;
    const float i0 = (SQRT_PI_HALF / s_ga) * val;
    const float i1 = (kr - kx) / (2.0f * ga) - mu * i0;
    w0[idx] = coef * i0;
    w1[idx] = coef * i1;
}
"""

_RADIAL_GL_KERNEL_SRC = r"""
extern "C" __global__
void radial_gl_weights_kernel(
    const int kind_id,
    const double scale,
    const double length_scale,
    const double alpha,
    const int nu_id,
    const double* __restrict__ a_vec,
    const double* __restrict__ b_mat,
    const double* __restrict__ c_mat,
    const double* __restrict__ k_r,
    const double* __restrict__ k_x,
    const double* __restrict__ gl_t,
    const double* __restrict__ gl_wt,
    double* __restrict__ w0,
    double* __restrict__ w1,
    const int n_b,
    const int n_sv,
    const int n_gl
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const long long total = (long long)n_b * (long long)n_sv;
    if (idx >= total) return;

    const int b = (int)(idx / (long long)n_sv);
    const double a_b = a_vec[b];
    if (a_b <= 1e-24) {
        w0[idx] = 0.0;
        w1[idx] = 0.0;
        return;
    }

    const double b_ij = b_mat[idx];
    const double c_ij = c_mat[idx];
    const double ell2 = length_scale * length_scale;
    const double inv_ell = 1.0 / length_scale;
    const double rq_denom = 2.0 * alpha * ell2;
    const double SQRT_3 = 1.7320508075688772935274463415059;
    const double SQRT_5 = 2.2360679774997896964091736687313;

    // Tiny chord length away from any SV cusp: direct GL avoids (k_x - k_r)/a cancellation
    if (a_b < 1e-7 * ell2 && c_ij > 1e-10 * ell2) {
        const double rq_pref = -scale * (alpha / rq_denom);
        const double rq_exp = -alpha - 1.0;
        double acc0 = 0.0;
        double acc1 = 0.0;
        for (int q = 0; q < n_gl; ++q) {
            const double t = gl_t[q];
            const double wt = gl_wt[q];
            double u = a_b * t * t + b_ij * t + c_ij;
            if (u < 0.0) u = 0.0;
            double gp;
            if (kind_id == 0) {
                const double base = 1.0 + u / rq_denom;
                gp = rq_pref * pow(base, rq_exp);
            } else {
                const double r = (u > 0.0) ? (sqrt(u) * inv_ell) : 0.0;
                if (nu_id == 0) {
                    gp = (r > 1e-12) ? (-scale * exp(-r) / (2.0 * ell2 * r)) : 0.0;
                } else if (nu_id == 1) {
                    gp = -scale * (1.5 / ell2) * exp(-SQRT_3 * r);
                } else {
                    const double s5 = SQRT_5 * r;
                    gp = -scale * (5.0 / (6.0 * ell2)) * (1.0 + s5) * exp(-s5);
                }
            }
            const double tw = 2.0 * wt * gp;
            acc0 += tw;
            acc1 += tw * t;
        }
        w0[idx] = acc0;
        w1[idx] = acc1;
        return;
    }

    const double t_star = -b_ij / (2.0 * a_b);
    double kappa = c_ij - (b_ij * b_ij) / (4.0 * a_b);
    if (kappa < 0.0) kappa = 0.0;
    double dk = k_x[idx] - k_r[idx];

    double m_ref = a_b;
    if (ell2 > m_ref) m_ref = ell2;
    if (c_ij > m_ref) m_ref = c_ij;
    const double tol_k = 1e-28 * m_ref;
    if (kappa <= tol_k) {
        if (kind_id == 1 && nu_id == 0 && c_ij <= tol_k) {
            dk = scale * expm1(-sqrt(a_b) * inv_ell);
        }
        w0[idx] = 0.0;
        w1[idx] = dk / a_b;
        return;
    }

    double w0_val = 0.0;
    if (kind_id == 0) {
        const double s = sqrt((kappa + rq_denom) / a_b);
        const double th0 = atan(-t_star / s);
        const double th1 = atan((1.0 - t_star) / s);
        const double th_peak = (th0 <= 0.0 && 0.0 <= th1) ? 0.0 : ((th0 > 0.0) ? th0 : th1);
        const double cos_cut = cos(th_peak) * exp(-22.5 / alpha);
        double lo = th0;
        double hi = th1;
        if (cos_cut < 1.0) {
            const double th_max = acos(cos_cut > 0.0 ? cos_cut : 0.0);
            if (-th_max > lo) lo = -th_max;
            if (th_max < hi) hi = th_max;
        }
        if (hi > lo) {
            const double pref = -2.0 * scale * (alpha / rq_denom) * pow(1.0 + kappa / rq_denom, -alpha - 1.0) * s;
            const double two_a = 2.0 * alpha;
            double acc = 0.0;
            const int n_segs = (lo < 0.0 && hi > 0.0) ? 2 : 1;
            for (int seg = 0; seg < n_segs; ++seg) {
                const double sa = (n_segs == 2) ? ((seg == 0) ? lo : 0.0) : lo;
                const double sb = (n_segs == 2) ? ((seg == 0) ? 0.0 : hi) : hi;
                const double span = sb - sa;
                for (int q = 0; q < n_gl; ++q) {
                    const double th = sa + span * gl_t[q];
                    acc += span * gl_wt[q] * pow(cos(th), two_a);
                }
            }
            w0_val = pref * acc;
        }
    } else {
        const double s = sqrt(kappa / a_b);
        const double r0 = sqrt(kappa) * inv_ell;
        const double th0 = asinh(-t_star / s);
        const double th1 = asinh((1.0 - t_star) / s);
        const double beta = (nu_id == 0) ? 1.0 : ((nu_id == 1) ? SQRT_3 : SQRT_5);
        const double th_peak = (th0 <= 0.0 && 0.0 <= th1) ? 0.0 : ((th0 > 0.0) ? th0 : th1);
        const double th_max = acosh(cosh(th_peak) + 45.0 / (beta * r0));
        double lo = th0;
        double hi = th1;
        if (-th_max > lo) lo = -th_max;
        if (th_max < hi) hi = th_max;
        if (hi > lo) {
            double pref;
            if (nu_id == 0) {
                pref = -scale / (length_scale * sqrt(a_b));
            } else if (nu_id == 1) {
                pref = -scale * (3.0 / ell2) * s;
            } else {
                pref = -scale * (5.0 / (3.0 * ell2)) * s;
            }
            double acc = 0.0;
            const int n_segs = (lo < 0.0 && hi > 0.0) ? 2 : 1;
            for (int seg = 0; seg < n_segs; ++seg) {
                const double sa = (n_segs == 2) ? ((seg == 0) ? lo : 0.0) : lo;
                const double sb = (n_segs == 2) ? ((seg == 0) ? 0.0 : hi) : hi;
                const double span = sb - sa;
                for (int q = 0; q < n_gl; ++q) {
                    const double th = sa + span * gl_t[q];
                    const double ch = cosh(th);
                    const double r = r0 * ch;
                    double val;
                    if (nu_id == 0) {
                        val = exp(-r);
                    } else if (nu_id == 1) {
                        val = exp(-beta * r) * ch;
                    } else {
                        const double br = beta * r;
                        val = (1.0 + br) * exp(-br) * ch;
                    }
                    acc += span * gl_wt[q] * val;
                }
            }
            w0_val = pref * acc;
        }
    }

    w0[idx] = w0_val;
    w1[idx] = dk / a_b + t_star * w0_val;
}
"""

_LAPLACIAN_DL_KERNELS_SRC = r"""
extern "C" __global__
void laplacian_l1_secant_kernel(
    const double gamma,
    const double scale,
    const double* __restrict__ z_x,
    const double* __restrict__ z_r,
    const double* __restrict__ sv,
    const double* __restrict__ w_vec,
    const int has_weights,
    double* __restrict__ k_x_out,
    double* __restrict__ k_r_out,
    double* __restrict__ mult_out,
    const int n_b,
    const int n_sv,
    const int n_feat
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const long long total = (long long)n_b * (long long)n_sv;
    if (idx >= total) return;

    const int b = (int)(idx / (long long)n_sv);
    const int i = (int)(idx % (long long)n_sv);
    const double* xb = z_x + (long long)b * n_feat;
    const double* rb = z_r + (long long)b * n_feat;
    const double* svi = sv + (long long)i * n_feat;

    double u_x = 0.0;
    double u_r = 0.0;
    if (has_weights) {
        for (int j = 0; j < n_feat; ++j) {
            const double wj = w_vec[j];
            const double svj = svi[j];
            u_x += wj * fabs(xb[j] - svj);
            u_r += wj * fabs(rb[j] - svj);
        }
    } else {
        for (int j = 0; j < n_feat; ++j) {
            const double svj = svi[j];
            u_x += fabs(xb[j] - svj);
            u_r += fabs(rb[j] - svj);
        }
    }

    const double kx = scale * exp(-gamma * u_x);
    const double kr = scale * exp(-gamma * u_r);
    k_x_out[idx] = kx;
    k_r_out[idx] = kr;

    const double du = u_x - u_r;
    if (fabs(du) > 1e-12) {
        mult_out[idx] = (kx - kr) / du;
    } else {
        mult_out[idx] = -scale * gamma * exp(-0.5 * gamma * (u_x + u_r));
    }
}

extern "C" __global__
void laplacian_deeplift_attr_kernel(
    const double* __restrict__ z_x,
    const double* __restrict__ z_r,
    const double* __restrict__ sv,
    const double* __restrict__ dc,
    const double* __restrict__ mult,
    const double* __restrict__ w_vec,
    const int has_weights,
    double* __restrict__ attr,
    const int n_b,
    const int n_out,
    const int n_sv,
    const int n_feat
) {
    // One block of 128 threads per (b, c, j) output entry; reduces over i in [0, n_sv)
    const int out_idx = blockIdx.x;
    const int j = out_idx % n_feat;
    const int bc = out_idx / n_feat;
    const int c = bc % n_out;
    const int b = bc / n_out;

    const double x_bj = z_x[(long long)b * n_feat + j];
    const double r_bj = z_r[(long long)b * n_feat + j];
    const double* mult_b = mult + (long long)b * n_sv;
    const double* dc_c = dc + (long long)c * n_sv;

    double acc = 0.0;
    for (int i = threadIdx.x; i < n_sv; i += blockDim.x) {
        const double sv_ij = sv[(long long)i * n_feat + j];
        const double dh = fabs(x_bj - sv_ij) - fabs(r_bj - sv_ij);
        acc += mult_b[i] * dc_c[i] * dh;
    }

    __shared__ double sdata[128];
    const int tid = threadIdx.x;
    sdata[tid] = acc;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const double wj = has_weights ? w_vec[j] : 1.0;
        attr[out_idx] = wj * sdata[0];
    }
}
"""

_RBF_IG_KERNEL = cp.RawKernel(_RBF_IG_KERNEL_SRC, "rbf_ig_weights_kernel")
_RBF_IG_KERNEL_F32 = cp.RawKernel(_RBF_IG_KERNEL_F32_SRC, "rbf_ig_weights_kernel_f32")
_RADIAL_GL_KERNEL = cp.RawKernel(_RADIAL_GL_KERNEL_SRC, "radial_gl_weights_kernel")
_RADIAL_GL_KERNEL_F32 = cp.RawKernel(
    _RADIAL_GL_KERNEL_SRC.replace(
        "void radial_gl_weights_kernel(", "void radial_gl_weights_kernel_f32("
    )
    .replace("const double* __restrict__ a_vec,", "const float* __restrict__ a_vec,")
    .replace("const double* __restrict__ b_mat,", "const float* __restrict__ b_mat,")
    .replace("const double* __restrict__ c_mat,", "const float* __restrict__ c_mat,")
    .replace("const double* __restrict__ k_r,", "const float* __restrict__ k_r,")
    .replace("const double* __restrict__ k_x,", "const float* __restrict__ k_x,")
    .replace("double* __restrict__ w0,", "float* __restrict__ w0,")
    .replace("double* __restrict__ w1,", "float* __restrict__ w1,"),
    "radial_gl_weights_kernel_f32",
)
_LAP_SECANT_KERNEL = cp.RawKernel(_LAPLACIAN_DL_KERNELS_SRC, "laplacian_l1_secant_kernel")
_LAP_ATTR_KERNEL = cp.RawKernel(_LAPLACIAN_DL_KERNELS_SRC, "laplacian_deeplift_attr_kernel")
_LAPLACIAN_DL_F32_SRC = (
    _LAPLACIAN_DL_KERNELS_SRC.replace(
        "void laplacian_l1_secant_kernel(", "void laplacian_l1_secant_kernel_f32("
    )
    .replace(
        "void laplacian_deeplift_attr_kernel(", "void laplacian_deeplift_attr_kernel_f32("
    )
    .replace("const double* __restrict__ z_x,", "const float* __restrict__ z_x,")
    .replace("const double* __restrict__ z_r,", "const float* __restrict__ z_r,")
    .replace("const double* __restrict__ sv,", "const float* __restrict__ sv,")
    .replace("const double* xb = z_x", "const float* xb = z_x")
    .replace("const double* rb = z_r", "const float* rb = z_r")
    .replace("const double* svi = sv", "const float* svi = sv")
)
_LAP_SECANT_KERNEL_F32 = cp.RawKernel(_LAPLACIAN_DL_F32_SRC, "laplacian_l1_secant_kernel_f32")
_LAP_ATTR_KERNEL_F32 = cp.RawKernel(_LAPLACIAN_DL_F32_SRC, "laplacian_deeplift_attr_kernel_f32")

_GL_CACHE: dict[int, tuple[cp.ndarray, cp.ndarray]] = {}


def _get_gl_device(gl_t_host, gl_wt_host) -> tuple[cp.ndarray, cp.ndarray]:
    dev_id = int(cp.cuda.runtime.getDevice())
    pair = _GL_CACHE.get(dev_id)
    if pair is None:
        pair = (
            cp.ascontiguousarray(cp.asarray(gl_t_host, dtype=cp.float64)),
            cp.ascontiguousarray(cp.asarray(gl_wt_host, dtype=cp.float64)),
        )
        _GL_CACHE[dev_id] = pair
    return pair


def rbf_ig_weights_cupy(
    gamma: float,
    scale: float,
    a_vec: cp.ndarray,
    b_mat: cp.ndarray,
    c_mat: cp.ndarray,
    k_r: cp.ndarray,
    k_x: cp.ndarray,
    dc: cp.ndarray,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Single-pass fused CUDA RBF IG weights returning ``(w0[B, n_sv], w1_dc[B, C])``.

    Dispatches automatically to native ``float32`` ``erfcxf`` (with ``double`` fallback
    for ``gamma * a < 1e-3``) when inputs are ``float32``, keeping ``w1_dc`` in ``float64``.
    """
    use_f32 = b_mat.dtype == cp.float32
    io_dt = cp.float32 if use_f32 else cp.float64
    a_c = cp.ascontiguousarray(a_vec, dtype=io_dt)
    b_c = cp.ascontiguousarray(b_mat, dtype=io_dt)
    c_c = cp.ascontiguousarray(c_mat, dtype=io_dt)
    kr_c = cp.ascontiguousarray(k_r, dtype=io_dt)
    kx_c = cp.ascontiguousarray(k_x, dtype=io_dt)

    n_b, n_sv = b_c.shape
    w0 = cp.empty((n_b, n_sv), dtype=io_dt)
    w1 = cp.empty((n_b, n_sv), dtype=io_dt)

    total = n_b * n_sv
    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel = _RBF_IG_KERNEL_F32 if use_f32 else _RBF_IG_KERNEL
        kernel(
            (blocks,),
            (threads,),
            (
                float(gamma),
                float(scale),
                a_c,
                b_c,
                c_c,
                kr_c,
                kx_c,
                w0,
                w1,
                int(n_b),
                int(n_sv),
            ),
        )
    w1_f64 = w1.astype(cp.float64) if use_f32 else w1
    return w0, w1_f64 @ dc.T


def radial_gl_weights_cupy(
    kind: str,
    scale: float,
    length_scale: float,
    alpha: float,
    nu: float,
    a_vec: cp.ndarray,
    b_mat: cp.ndarray,
    c_mat: cp.ndarray,
    k_r: cp.ndarray,
    k_x: cp.ndarray,
    dc: cp.ndarray,
    gl_t_host,
    gl_wt_host,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Register-fused CUDA radial IG weights for RQ & Matérn returning ``(w0, w1_dc)``.

    Supports ``float32`` I/O with ``double`` register integration for mixed-precision mode.
    """
    kind_id = 0 if kind == "rational_quadratic" else 1
    if nu == 0.5:
        nu_id = 0
    elif nu == 1.5:
        nu_id = 1
    else:
        nu_id = 2

    use_f32 = b_mat.dtype == cp.float32
    io_dt = cp.float32 if use_f32 else cp.float64
    a_c = cp.ascontiguousarray(a_vec, dtype=io_dt)
    b_c = cp.ascontiguousarray(b_mat, dtype=io_dt)
    c_c = cp.ascontiguousarray(c_mat, dtype=io_dt)
    kr_c = cp.ascontiguousarray(k_r, dtype=io_dt)
    kx_c = cp.ascontiguousarray(k_x, dtype=io_dt)
    gl_t_dev, gl_wt_dev = _get_gl_device(gl_t_host, gl_wt_host)

    n_b, n_sv = b_c.shape
    w0 = cp.empty((n_b, n_sv), dtype=io_dt)
    w1 = cp.empty((n_b, n_sv), dtype=io_dt)

    total = n_b * n_sv
    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        kernel = _RADIAL_GL_KERNEL_F32 if use_f32 else _RADIAL_GL_KERNEL
        kernel(
            (blocks,),
            (threads,),
            (
                int(kind_id),
                float(scale),
                float(length_scale),
                float(alpha),
                int(nu_id),
                a_c,
                b_c,
                c_c,
                kr_c,
                kx_c,
                gl_t_dev,
                gl_wt_dev,
                w0,
                w1,
                int(n_b),
                int(n_sv),
                int(gl_t_dev.shape[0]),
            ),
        )
    w1_f64 = w1.astype(cp.float64) if use_f32 else w1
    return w0, w1_f64 @ dc.T


def laplacian_deeplift_batch_cupy(
    gamma: float,
    scale: float,
    sv: cp.ndarray,
    dc: cp.ndarray,
    intercept: cp.ndarray,
    w_vec: cp.ndarray | None,
    z_x: cp.ndarray,
    z_r: cp.ndarray,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Zero-3D-tensor fused CUDA Laplacian (L1) DeepLIFT (supports float32/float64 inputs)."""
    use_f32 = sv.dtype == cp.float32
    in_dt = cp.float32 if use_f32 else cp.float64
    zx_c = cp.ascontiguousarray(z_x, dtype=in_dt)
    zr_c = cp.ascontiguousarray(z_r, dtype=in_dt)
    sv_c = cp.ascontiguousarray(sv, dtype=in_dt)
    dc_c = cp.ascontiguousarray(dc, dtype=cp.float64)

    has_weights = 1 if w_vec is not None else 0
    w_c = (
        cp.ascontiguousarray(w_vec, dtype=cp.float64)
        if w_vec is not None
        else cp.empty(1, dtype=cp.float64)
    )

    n_b, n_feat = zx_c.shape
    n_sv = sv_c.shape[0]
    n_out = dc_c.shape[0]

    k_x = cp.empty((n_b, n_sv), dtype=cp.float64)
    k_r = cp.empty((n_b, n_sv), dtype=cp.float64)
    mult = cp.empty((n_b, n_sv), dtype=cp.float64)

    total_pairs = n_b * n_sv
    if total_pairs > 0:
        threads = 256
        blocks = (total_pairs + threads - 1) // threads
        secant_k = _LAP_SECANT_KERNEL_F32 if use_f32 else _LAP_SECANT_KERNEL
        secant_k(
            (blocks,),
            (threads,),
            (
                float(gamma),
                float(scale),
                zx_c,
                zr_c,
                sv_c,
                w_c,
                int(has_weights),
                k_x,
                k_r,
                mult,
                int(n_b),
                int(n_sv),
                int(n_feat),
            ),
        )

    f_x = k_x @ dc_c.T + intercept[None, :]
    f_r = k_r @ dc_c.T + intercept[None, :]

    attr = cp.empty((n_b, n_out, n_feat), dtype=cp.float64)
    n_out_entries = n_b * n_out * n_feat
    if n_out_entries > 0:
        attr_k = _LAP_ATTR_KERNEL_F32 if use_f32 else _LAP_ATTR_KERNEL
        attr_k(
            (n_out_entries,),
            (128,),
            (
                zx_c,
                zr_c,
                sv_c,
                dc_c,
                mult,
                w_c,
                int(has_weights),
                attr,
                int(n_b),
                int(n_out),
                int(n_sv),
                int(n_feat),
            ),
        )
    return attr, f_x, f_r


_PRODUCT_SHAPLEY_KERNELS_SRC = r"""
extern "C" __global__
void product_shapley_logp_kernel(
    const int is_l1,
    const double gamma,
    const double scale,
    const double* __restrict__ z_x,
    const double* __restrict__ z_r,
    const double* __restrict__ sv,
    const double* __restrict__ w_vec,
    const int has_weights,
    const double* __restrict__ gl_t,
    double* __restrict__ log_p_out,
    double* __restrict__ k_x_out,
    double* __restrict__ k_r_out,
    const int n_b,
    const int n_sv,
    const int n_feat,
    const int n_gl
) {
    const long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    const long long total = (long long)n_b * (long long)n_sv * (long long)n_gl;
    if (idx >= total) return;

    const int q = (int)(idx % (long long)n_gl);
    const long long bi = idx / (long long)n_gl;
    const int i = (int)(bi % (long long)n_sv);
    const int b = (int)(bi / (long long)n_sv);

    const double* xb = z_x + (long long)b * n_feat;
    const double* rb = z_r + (long long)b * n_feat;
    const double* svi = sv + (long long)i * n_feat;

    const double t = gl_t[q];
    const double omt = 1.0 - t;
    double log_p = 0.0;
    double sum_u = 0.0;
    double sum_v = 0.0;

    for (int j = 0; j < n_feat; ++j) {
        const double gw = has_weights ? (gamma * w_vec[j]) : gamma;
        const double svj = svi[j];
        const double dx = xb[j] - svj;
        const double dr = rb[j] - svj;
        const double uj = (is_l1 == 0) ? (gw * dx * dx) : (gw * fabs(dx));
        const double vj = (is_l1 == 0) ? (gw * dr * dr) : (gw * fabs(dr));
        sum_u += uj;
        sum_v += vj;
        const double mj = (uj < vj) ? uj : vj;
        log_p -= mj;
        if (uj != vj) {
            const double aj = exp(-(uj - mj));
            const double bj = exp(-(vj - mj));
            log_p += log(omt * bj + t * aj);
        }
    }

    log_p_out[idx] = log_p;
    if (q == 0) {
        k_x_out[bi] = scale * exp(-sum_u);
        k_r_out[bi] = scale * exp(-sum_v);
    }
}

extern "C" __global__
void product_shapley_attr_kernel(
    const int is_l1,
    const double gamma,
    const double scale,
    const double* __restrict__ z_x,
    const double* __restrict__ z_r,
    const double* __restrict__ sv,
    const double* __restrict__ dc,
    const double* __restrict__ w_vec,
    const int has_weights,
    const double* __restrict__ gl_t,
    const double* __restrict__ gl_wt,
    const double* __restrict__ log_p,
    double* __restrict__ attr,
    const int n_b,
    const int n_out,
    const int n_sv,
    const int n_feat,
    const int n_gl
) {
    // One block of 128 threads per (b, c, j) entry; reduces over i in [0, n_sv)
    const int out_idx = blockIdx.x;
    const int j = out_idx % n_feat;
    const int bc = out_idx / n_feat;
    const int c = bc % n_out;
    const int b = bc / n_out;

    const double gw = has_weights ? (gamma * w_vec[j]) : gamma;
    const double x_bj = z_x[(long long)b * n_feat + j];
    const double r_bj = z_r[(long long)b * n_feat + j];
    const double* dc_c = dc + (long long)c * n_sv;

    double acc = 0.0;
    for (int i = threadIdx.x; i < n_sv; i += blockDim.x) {
        const double sv_ij = sv[(long long)i * n_feat + j];
        const double dx = x_bj - sv_ij;
        const double dr = r_bj - sv_ij;
        const double uj = (is_l1 == 0) ? (gw * dx * dx) : (gw * fabs(dx));
        const double vj = (is_l1 == 0) ? (gw * dr * dr) : (gw * fabs(dr));
        if (uj == vj) continue;
        const double mj = (uj < vj) ? uj : vj;
        const double aj = exp(-(uj - mj));
        const double bj = exp(-(vj - mj));
        const double dab = aj - bj;
        if (dab == 0.0) continue;

        const double* lp_bi = log_p + ((long long)b * n_sv + (long long)i) * (long long)n_gl;
        double phi_sum = 0.0;
        for (int q = 0; q < n_gl; ++q) {
            const double t = gl_t[q];
            const double g = (1.0 - t) * bj + t * aj;
            const double lp = lp_bi[q];
            if (lp > -700.0) {
                phi_sum += gl_wt[q] * (exp(lp) / g);
            } else {
                phi_sum += gl_wt[q] * exp(lp - log(g));
            }
        }
        acc += dc_c[i] * dab * phi_sum;
    }

    __shared__ double sdata[128];
    const int tid = threadIdx.x;
    sdata[tid] = acc;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        attr[out_idx] = scale * sdata[0];
    }
}
"""

_PROD_SHAP_LOGP_KERNEL = cp.RawKernel(_PRODUCT_SHAPLEY_KERNELS_SRC, "product_shapley_logp_kernel")
_PROD_SHAP_ATTR_KERNEL = cp.RawKernel(_PRODUCT_SHAPLEY_KERNELS_SRC, "product_shapley_attr_kernel")
_PRODUCT_SHAPLEY_F32_SRC = (
    _PRODUCT_SHAPLEY_KERNELS_SRC.replace(
        "void product_shapley_logp_kernel(", "void product_shapley_logp_kernel_f32("
    )
    .replace("void product_shapley_attr_kernel(", "void product_shapley_attr_kernel_f32(")
    .replace("const double* __restrict__ z_x,", "const float* __restrict__ z_x,")
    .replace("const double* __restrict__ z_r,", "const float* __restrict__ z_r,")
    .replace("const double* __restrict__ sv,", "const float* __restrict__ sv,")
    .replace("const double* xb = z_x", "const float* xb = z_x")
    .replace("const double* rb = z_r", "const float* rb = z_r")
    .replace("const double* svi = sv", "const float* svi = sv")
)
_PROD_SHAP_LOGP_KERNEL_F32 = cp.RawKernel(
    _PRODUCT_SHAPLEY_F32_SRC, "product_shapley_logp_kernel_f32"
)
_PROD_SHAP_ATTR_KERNEL_F32 = cp.RawKernel(
    _PRODUCT_SHAPLEY_F32_SRC, "product_shapley_attr_kernel_f32"
)

_SHAP_GL_CACHE: dict[tuple[int, int], tuple[cp.ndarray, cp.ndarray]] = {}


def _get_shap_gl_device(gl_t_host, gl_wt_host) -> tuple[cp.ndarray, cp.ndarray]:
    key = (int(cp.cuda.runtime.getDevice()), int(gl_t_host.shape[0]))
    pair = _SHAP_GL_CACHE.get(key)
    if pair is None:
        pair = (
            cp.ascontiguousarray(cp.asarray(gl_t_host, dtype=cp.float64)),
            cp.ascontiguousarray(cp.asarray(gl_wt_host, dtype=cp.float64)),
        )
        _SHAP_GL_CACHE[key] = pair
    return pair


def product_shapley_batch_cupy(
    is_l1: bool,
    gamma: float,
    scale: float,
    sv: cp.ndarray,
    dc: cp.ndarray,
    intercept: cp.ndarray,
    w_vec: cp.ndarray | None,
    z_x: cp.ndarray,
    z_r: cp.ndarray,
    gl_t_host,
    gl_wt_host,
) -> tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
    """Fused CUDA exact interventional Shapley for RBF & Laplacian product kernels."""
    use_f32 = sv.dtype == cp.float32
    in_dt = cp.float32 if use_f32 else cp.float64
    zx_c = cp.ascontiguousarray(z_x, dtype=in_dt)
    zr_c = cp.ascontiguousarray(z_r, dtype=in_dt)
    sv_c = cp.ascontiguousarray(sv, dtype=in_dt)
    dc_c = cp.ascontiguousarray(dc, dtype=cp.float64)
    gl_t_dev, gl_wt_dev = _get_shap_gl_device(gl_t_host, gl_wt_host)

    has_weights = 1 if w_vec is not None else 0
    w_c = (
        cp.ascontiguousarray(w_vec, dtype=cp.float64)
        if w_vec is not None
        else cp.empty(1, dtype=cp.float64)
    )

    n_b, n_feat = zx_c.shape
    n_sv = sv_c.shape[0]
    n_out = dc_c.shape[0]
    n_gl = int(gl_t_dev.shape[0])
    l1_flag = 1 if is_l1 else 0

    attr = cp.empty((n_b, n_out, n_feat), dtype=cp.float64)
    f_x = cp.empty((n_b, n_out), dtype=cp.float64)
    f_r = cp.empty((n_b, n_out), dtype=cp.float64)

    # Cap log_p scratch buffer to ~64 MB per sub-batch
    max_b = max(1, int(64_000_000 // max(1, n_sv * n_gl * 8)))
    logp_k = _PROD_SHAP_LOGP_KERNEL_F32 if use_f32 else _PROD_SHAP_LOGP_KERNEL
    attr_k = _PROD_SHAP_ATTR_KERNEL_F32 if use_f32 else _PROD_SHAP_ATTR_KERNEL

    for start in range(0, n_b, max_b):
        end = min(start + max_b, n_b)
        b_sz = end - start
        zx_sub = cp.ascontiguousarray(zx_c[start:end])
        zr_sub = cp.ascontiguousarray(zr_c[start:end])

        log_p = cp.empty((b_sz, n_sv, n_gl), dtype=cp.float64)
        k_x = cp.empty((b_sz, n_sv), dtype=cp.float64)
        k_r = cp.empty((b_sz, n_sv), dtype=cp.float64)

        total_logp = b_sz * n_sv * n_gl
        if total_logp > 0:
            threads = 256
            blocks = (total_logp + threads - 1) // threads
            logp_k(
                (blocks,),
                (threads,),
                (
                    int(l1_flag),
                    float(gamma),
                    float(scale),
                    zx_sub,
                    zr_sub,
                    sv_c,
                    w_c,
                    int(has_weights),
                    gl_t_dev,
                    log_p,
                    k_x,
                    k_r,
                    int(b_sz),
                    int(n_sv),
                    int(n_feat),
                    int(n_gl),
                ),
            )

        f_x[start:end] = k_x @ dc_c.T + intercept[None, :]
        f_r[start:end] = k_r @ dc_c.T + intercept[None, :]

        attr_sub = cp.empty((b_sz, n_out, n_feat), dtype=cp.float64)
        n_out_entries = b_sz * n_out * n_feat
        if n_out_entries > 0:
            attr_k(
                (n_out_entries,),
                (128,),
                (
                    int(l1_flag),
                    float(gamma),
                    float(scale),
                    zx_sub,
                    zr_sub,
                    sv_c,
                    dc_c,
                    w_c,
                    int(has_weights),
                    gl_t_dev,
                    gl_wt_dev,
                    log_p,
                    attr_sub,
                    int(b_sz),
                    int(n_out),
                    int(n_sv),
                    int(n_feat),
                    int(n_gl),
                ),
            )
        attr[start:end] = attr_sub

    return attr, f_x, f_r
