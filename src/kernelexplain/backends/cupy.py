"""Fused CuPy CUDA kernels for kernelexplain.

Eliminates multi-pass VRAM traffic and Python launch overhead on GPU for:
- Exact closed-form RBF Integrated Gradients (single-pass native CUDA ``erfcx``)
- Rational Quadratic & Matérn 1D Gauss-Legendre Integrated Gradients (register-fused)
- Laplacian (L1) DeepLIFT (zero 3D-tensor allocation)
"""

from __future__ import annotations

import cupy as cp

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
    const double rq_pref = -scale * (alpha / rq_denom);
    const double rq_exp = -alpha - 1.0;
    const double SQRT_3 = 1.7320508075688772935274463415059;
    const double SQRT_5 = 2.2360679774997896964091736687313;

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
_RADIAL_GL_KERNEL = cp.RawKernel(_RADIAL_GL_KERNEL_SRC, "radial_gl_weights_kernel")
_LAP_SECANT_KERNEL = cp.RawKernel(_LAPLACIAN_DL_KERNELS_SRC, "laplacian_l1_secant_kernel")
_LAP_ATTR_KERNEL = cp.RawKernel(_LAPLACIAN_DL_KERNELS_SRC, "laplacian_deeplift_attr_kernel")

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
    """Single-pass fused CUDA RBF IG weights returning ``(w0[B, n_sv], w1_dc[B, C])``."""
    a_c = cp.ascontiguousarray(a_vec, dtype=cp.float64)
    b_c = cp.ascontiguousarray(b_mat, dtype=cp.float64)
    c_c = cp.ascontiguousarray(c_mat, dtype=cp.float64)
    kr_c = cp.ascontiguousarray(k_r, dtype=cp.float64)
    kx_c = cp.ascontiguousarray(k_x, dtype=cp.float64)

    n_b, n_sv = b_c.shape
    w0 = cp.empty((n_b, n_sv), dtype=cp.float64)
    w1 = cp.empty((n_b, n_sv), dtype=cp.float64)

    total = n_b * n_sv
    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        _RBF_IG_KERNEL(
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
    return w0, w1 @ dc.T


def radial_gl_weights_cupy(
    kind: str,
    scale: float,
    length_scale: float,
    alpha: float,
    nu: float,
    a_vec: cp.ndarray,
    b_mat: cp.ndarray,
    c_mat: cp.ndarray,
    dc: cp.ndarray,
    gl_t_host,
    gl_wt_host,
) -> tuple[cp.ndarray, cp.ndarray]:
    """Register-fused CUDA 32-pt GL weights for RQ & Matérn returning ``(w0, w1_dc)``."""
    kind_id = 0 if kind == "rational_quadratic" else 1
    if nu == 0.5:
        nu_id = 0
    elif nu == 1.5:
        nu_id = 1
    else:
        nu_id = 2

    a_c = cp.ascontiguousarray(a_vec, dtype=cp.float64)
    b_c = cp.ascontiguousarray(b_mat, dtype=cp.float64)
    c_c = cp.ascontiguousarray(c_mat, dtype=cp.float64)
    gl_t_dev, gl_wt_dev = _get_gl_device(gl_t_host, gl_wt_host)

    n_b, n_sv = b_c.shape
    w0 = cp.empty((n_b, n_sv), dtype=cp.float64)
    w1 = cp.empty((n_b, n_sv), dtype=cp.float64)

    total = n_b * n_sv
    if total > 0:
        threads = 256
        blocks = (total + threads - 1) // threads
        _RADIAL_GL_KERNEL(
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
                gl_t_dev,
                gl_wt_dev,
                w0,
                w1,
                int(n_b),
                int(n_sv),
                int(gl_t_dev.shape[0]),
            ),
        )
    return w0, w1 @ dc.T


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
    """Zero-3D-tensor fused CUDA Laplacian (L1) DeepLIFT."""
    zx_c = cp.ascontiguousarray(z_x, dtype=cp.float64)
    zr_c = cp.ascontiguousarray(z_r, dtype=cp.float64)
    sv_c = cp.ascontiguousarray(sv, dtype=cp.float64)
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
        _LAP_SECANT_KERNEL(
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
        _LAP_ATTR_KERNEL(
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
    zx_c = cp.ascontiguousarray(z_x, dtype=cp.float64)
    zr_c = cp.ascontiguousarray(z_r, dtype=cp.float64)
    sv_c = cp.ascontiguousarray(sv, dtype=cp.float64)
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
            _PROD_SHAP_LOGP_KERNEL(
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
            _PROD_SHAP_ATTR_KERNEL(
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
