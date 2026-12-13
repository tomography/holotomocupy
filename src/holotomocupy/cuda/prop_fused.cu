// prop_fused.cu -- Propagation.D / DT (prop_fused.py) for an n x n detector, FFT size N = 2n.
//
//   D psi = crop( IFFT2( H * FFT2( pad(psi) ) ) ),   H[ky, kx] = hy[ky] hx[kx]  (1/N^2 is in hx)
//
// pad (symmetric, as pad_fwd_kernel) and crop act on one axis at a time, so each pass does them while
// loading / storing, and the intermediate t is [nb, n, N] instead of [nb, N, N]:
//   pass 1, rows    : pad in x, FFT                          psi -> t
//   pass 2, columns : pad in y, FFT, * H, IFFT, crop in y     t   -> t
//   pass 3, rows    : IFFT, crop in x                        t   -> out
// DT (adj = 1) is the adjoint: zero padding instead of pad, and fold (add the padded copies back, as
// pad_adj_kernel) instead of crop.
#define LPB_R 1
#define LPB_C 2
#include "fft_lines.cuh"

enum { n = N / 2 };

// Sample j (0..n) of a line sits at j + n/2 of the padded line, and its mirror copy at mirror(j).
__device__ __forceinline__ int mirror(int j) { return j < n / 2 ? n / 2 - 1 - j : 5 * n / 2 - 1 - j; }

// Pad: put sample j of a line at the centre and, for D, at its mirror copy (DT pads with zeros).
__device__ __forceinline__ void pad_put(float2* line, int j, float2 v, int adj) {
    line[j + n / 2] = v;
    line[mirror(j)] = adj ? zero2() : v;
}
// Output sample j of a padded line: D crops the centre, DT also adds the mirror copy.
__device__ __forceinline__ float2 crop_get(const float2* line, int j, int adj) {
    const float2 v = line[j + n / 2];
    return adj ? cuCaddf(v, line[mirror(j)]) : v;
}

// Pass 1, rows: pad in x, FFT.   x [nb, n, n] -> t [nb, n, N]
__global__ void __launch_bounds__(ROW_THREADS) rows_fwd(const float2* x, float2* t, int adj) {
    const int ls = line_stride(N, LPB_R, 0), b = blockIdx.y, r0 = blockIdx.x * LPB_R;
    for (int i = thread_id(); i < LPB_R * n; i += block_threads()) {
        const int l = i / n, j = i % n;
        const float2 v = r0 + l < n ? x[((size_t)b * n + r0 + l) * n + j] : zero2();
        pad_put(smem + l * ls, j, v, adj);
    }
    __syncthreads();
    fft_lines(smem, ls, 0, 1);
    for (int i = thread_id(); i < LPB_R * N; i += block_threads()) {
        const int l = i / N, e = i % N;
        if (r0 + l < n) t[((size_t)b * n + r0 + l) * N + e] = smem[l * ls + e];
    }
}

// Pass 2, columns: pad in y, FFT, * hy[ky] hx[kx], IFFT, crop in y.   t -> t (each block owns its columns)
__global__ void __launch_bounds__(COL_THREADS) cols(float2* t, const float2* hy, const float2* hx, int adj) {
    const int ls = line_stride(N, LPB_C, 1), b = blockIdx.y, c0 = blockIdx.x * LPB_C;
    float2* tb = t + (size_t)b * n * N;                 // image b: row j, column c at tb[j * N + c]
    for (int i = thread_id(); i < LPB_C * n; i += block_threads()) {
        const int l = i % LPB_C, j = i / LPB_C;          // neighbouring threads read neighbouring columns
        pad_put(smem + l * ls, j, tb[(size_t)j * N + c0 + l], adj);
    }
    __syncthreads();
    conv_lines(smem, ls, 1, hy, hx + c0, adj);
    for (int i = thread_id(); i < LPB_C * n; i += block_threads()) {
        const int l = i % LPB_C, j = i / LPB_C;
        tb[(size_t)j * N + c0 + l] = crop_get(smem + l * ls, j, adj);
    }
}

// Pass 3, rows: IFFT, crop in x.   t -> out [nb, n, n]
__global__ void __launch_bounds__(ROW_THREADS) rows_inv(const float2* t, float2* out, int adj) {
    const int ls = line_stride(N, LPB_R, 0), b = blockIdx.y, r0 = blockIdx.x * LPB_R;
    for (int i = thread_id(); i < LPB_R * N; i += block_threads()) {
        const int l = i / N, e = i % N;
        smem[l * ls + e] = r0 + l < n ? t[((size_t)b * n + r0 + l) * N + e] : zero2();
    }
    __syncthreads();
    fft_lines(smem, ls, 0, 0);
    for (int i = thread_id(); i < LPB_R * n; i += block_threads()) {
        const int l = i / n, j = i % n;
        if (r0 + l < n) out[((size_t)b * n + r0 + l) * n + j] = crop_get(smem + l * ls, j, adj);
    }
}

// x, out [nb, n, n]; tmp [nb, n, N]; hy, hx [N] (DT uses their conjugates).
static int run(const float2* x, float2* tmp, float2* out, const float2* hy, const float2* hx, int nb,
               cudaStream_t s, int adj) {
    const size_t row_smem = pass_smem(N, LPB_R, 0, FFT_ROW_FWD::shared_memory_size);
    const size_t col_smem = pass_smem(N, LPB_C, 1, FFT_COL_FWD::shared_memory_size);
    const dim3 row_grid((n + LPB_R - 1) / LPB_R, nb), col_grid(N / LPB_C, nb);
    allow_smem((const void*)rows_fwd, row_smem);
    allow_smem((const void*)cols, col_smem);
    allow_smem((const void*)rows_inv, row_smem);
    rows_fwd<<<row_grid, FFT_ROW_FWD::block_dim, row_smem, s>>>(x, tmp, adj);
    cols<<<col_grid, FFT_COL_FWD::block_dim, col_smem, s>>>(tmp, hy, hx, adj);
    rows_inv<<<row_grid, FFT_ROW_FWD::block_dim, row_smem, s>>>(tmp, out, adj);
    return (int)cudaGetLastError();
}

extern "C" int D_run(const float2* psi, float2* tmp, float2* out, const float2* hy, const float2* hx, int nb,
                     cudaStream_t s) {
    return run(psi, tmp, out, hy, hx, nb, s, 0);
}
extern "C" int DT_run(const float2* g, float2* tmp, float2* out, const float2* hy, const float2* hx, int nb,
                      cudaStream_t s) {
    return run(g, tmp, out, hy, hx, nb, s, 1);
}
