// fft_lines.cuh -- FFTs of lines held in shared memory, for the fused kernels (shift_fft_fused.cu,
// prop_fused.cu).  Plain CUDA C, except the few lines that declare the cuFFTDx FFT types: cuFFTDx is a
// C++ library and describes an FFT by a type.
//
// A kernel block holds a few lines of length N in shared memory.  It loads them from global memory,
// transforms them (fft_lines, conv_lines) and stores them, so the data goes through global memory once
// per pass.  N = R * M with M a size cuFFTDx supports natively (R = 1 if N itself is native): FFT(N) is
// R FFTs of length M on the sub-sequences x[R m + r] plus an R-point DFT across them (one radix-R step
// of Cooley-Tukey).  This avoids cuFFTDx's slow internal Bluestein for sizes such as 3584 = 7 x 512.
//
// Compile with -DRADIX=R -DFFT_M=M -DSM_VER=800 (fft_lines.py); the including .cu file defines LPB_R / LPB_C,
// the lines per block of its row / column passes.
#pragma once
#include <cuComplex.h>
#include <cufftdx.hpp>

enum { R = RADIX, M = FFT_M, N = RADIX * FFT_M };

// ---- cuFFTDx types: length-M FFTs, forward and inverse, R sub-FFTs per line, LPB_R lines per block
// in row passes and LPB_C in column passes.
#define FFT_M_TYPE(dir, lines)                                                                          \
    decltype(cufftdx::Block() + cufftdx::Size<FFT_M>() + cufftdx::Type<cufftdx::fft_type::c2c>() +      \
             cufftdx::Direction<cufftdx::fft_direction::dir>() + cufftdx::Precision<float>() +          \
             cufftdx::FFTsPerBlock<RADIX * (lines)>() + cufftdx::SM<SM_VER>())
typedef FFT_M_TYPE(forward, LPB_R) FFT_ROW_FWD;
typedef FFT_M_TYPE(inverse, LPB_R) FFT_ROW_INV;
typedef FFT_M_TYPE(forward, LPB_C) FFT_COL_FWD;
typedef FFT_M_TYPE(inverse, LPB_C) FFT_COL_INV;
typedef FFT_ROW_FWD::value_type fft_value;            // cuFFTDx's complex<float>

enum {
    EPT = FFT_ROW_FWD::elements_per_thread,            // thread x of a sub-FFT holds elements x + i * STRIDE
    STRIDE = FFT_ROW_FWD::stride,
    ROW_THREADS = FFT_ROW_FWD::max_threads_per_block,
    COL_THREADS = FFT_COL_FWD::max_threads_per_block,
};
static_assert(!FFT_ROW_FWD::requires_workspace, "FFT_M must be native in cuFFTDx");
static_assert(EPT * STRIDE == M && FFT_ROW_FWD::storage_size == EPT && FFT_COL_FWD::stride == STRIDE &&
              FFT_ROW_FWD::block_dim.y == R * LPB_R && FFT_COL_FWD::block_dim.y == R * LPB_C,
              "unexpected cuFFTDx layout");

extern __shared__ __align__(16) float2 smem[];      // the block's lines, and cuFFTDx's scratch

// Run the length-M FFT of this thread's registers v.  The lines' own shared memory L is cuFFTDx's
// scratch, so every thread must have read its data into registers before (hence the barriers).
__device__ __forceinline__ void fft_m(fft_value* v, int cols, int fwd, float2* L) {
    fft_value* scratch = (fft_value*)L;
    __syncthreads();
    if (cols) { if (fwd) FFT_COL_FWD().execute(v, scratch); else FFT_COL_INV().execute(v, scratch); }
    else      { if (fwd) FFT_ROW_FWD().execute(v, scratch); else FFT_ROW_INV().execute(v, scratch); }
    __syncthreads();
}

// ---- everything below is plain CUDA C

__device__ __forceinline__ float2 zero2(void) { return make_float2(0.f, 0.f); }
__device__ __forceinline__ float2 cscale(float s, float2 a) { return make_float2(s * a.x, s * a.y); }
__device__ __forceinline__ int thread_id(void) { return threadIdx.x + blockDim.x * threadIdx.y; }
__device__ __forceinline__ int block_threads(void) { return blockDim.x * blockDim.y; }

// Shared-memory stride between the block's lines.  Column passes pad it so that the threads of a warp,
// which work on neighbouring lines, hit different banks.
__host__ __device__ __forceinline__ int line_stride(int len, int lpb, int cols) { return len + (cols ? 16 / lpb : 0); }

// Dynamic shared memory of a pass: its lines, or cuFFTDx's scratch if larger (a multiple of 16 bytes).
static size_t pass_smem(int len, int lpb, int cols, size_t fft_bytes) {
    const size_t lines = (size_t)lpb * line_stride(len, lpb, cols) * sizeof(float2);
    return ((lines > fft_bytes ? lines : fft_bytes) + 15) / 16 * 16;
}

// Work item i of a block holding lpb lines of length len -> line l, element e.  Column passes take
// neighbouring lines first, so that neighbouring threads touch neighbouring columns in global memory.
__device__ __forceinline__ void line_elem(int i, int len, int lpb, int cols, int* l, int* e) {
    if (cols) { *l = i % lpb; *e = i / lpb; }
    else      { *l = i / len; *e = i % len; }
}

// Strided view of a [nb, lines, length] array: element e of line l of image b.
// Rows of an h x w image: ls = w, es = 1.  Columns: ls = 1, es = w.
typedef struct { float2* p; size_t img; int ls, es; } View;
__device__ __forceinline__ float2* at(View v, int b, int l, int e) {
    return v.p + b * v.img + (size_t)l * v.ls + (size_t)e * v.es;
}
static View rows_of(void* p, int h, int w) { View v = {(float2*)p, (size_t)h * w, w, 1}; return v; }
static View cols_of(void* p, int h, int w) { View v = {(float2*)p, (size_t)h * w, 1, w}; return v; }

// Allow kernel k more than the default 48 KB of dynamic shared memory.
static void allow_smem(const void* k, size_t bytes) {
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes);
}

// ---- FFT of length N = R * M of the block's lines (line l = threadIdx.y / R, sub-sequence
// r = threadIdx.y % R).  The R sub-FFTs Y_r are stored as the rows of an R x M block; then for each
// column k1:  X[k1 + M k2] = sum_r W_R^(r k2) W_N^(r k1) Y_r[k1].  The inverse runs backwards.

// Sub-FFTs.  Forward reads the decimated x[R m + r] and writes block row r (r M + k); inverse reads
// the block row and writes back decimated.
__device__ __forceinline__ void sub_ffts(float2* L, int ls, int cols, int fwd) {
    float2* line = L + (threadIdx.y / R) * ls;
    const int r = threadIdx.y % R;
    fft_value v[EPT];
#pragma unroll
    for (int i = 0; i < EPT; i++) {
        const int m = threadIdx.x + i * STRIDE;
        const float2 a = line[fwd ? R * m + r : r * M + m];
        v[i] = fft_value{a.x, a.y};
    }
    fft_m(v, cols, fwd, L);
#pragma unroll
    for (int i = 0; i < EPT; i++) {
        const int k = threadIdx.x + i * STRIDE;
        line[fwd ? r * M + k : R * k + r] = make_float2(v[i].x, v[i].y);
    }
    __syncthreads();
}

// c[j], s[j] = cos, sin(2 pi j / R): the coefficients of the R-point DFT.
__device__ __forceinline__ void roots_r(float* c, float* s) {
#pragma unroll
    for (int j = 0; j < R; j++) sincospif(2.f * j / R, &s[j], &c[j]);
}

// In-place R-point DFT of y (fwd: exp(-2 pi i jk / R), else +).  Terms j and R - j are paired:
// with a_j = y[j] + y[R-j], d_j = y[j] - y[R-j], A_k = sum_j a_j c[jk], B_k = sum_j d_j s[jk],
//   X[k] = y[0] + A_k -+ i B_k   and   X[R-k] = y[0] + A_k +- i B_k   (even R: + (-1)^k y[R/2] in A_k),
// a quarter of the multiplications of the plain sum.
__device__ __forceinline__ void dft_r(float2* y, const float* c, const float* s, int fwd) {
    const int H = (R - 1) / 2;
    float2 a[R], d[R], X[R];
#pragma unroll
    for (int j = 1; j <= H; j++) { a[j] = cuCaddf(y[j], y[R - j]); d[j] = cuCsubf(y[j], y[R - j]); }
#pragma unroll
    for (int k = 0; k <= R / 2; k++) {
        float2 A = y[0], B = zero2();
#pragma unroll
        for (int j = 1; j <= H; j++) {
            A = cuCaddf(A, cscale(c[j * k % R], a[j]));
            B = cuCaddf(B, cscale(s[j * k % R], d[j]));
        }
        if (R % 2 == 0) A = cuCaddf(A, cscale((k & 1) ? -1.f : 1.f, y[R / 2]));
        const float2 iB = make_float2(-B.y, B.x);
        X[k] = fwd ? cuCsubf(A, iB) : cuCaddf(A, iB);
        if (k > 0 && k < R - k) X[R - k] = fwd ? cuCaddf(A, iB) : cuCsubf(A, iB);
    }
#pragma unroll
    for (int j = 0; j < R; j++) y[j] = X[j];
}

// y[j] *= W_N^(j k1) (fwd) or its conjugate.
__device__ __forceinline__ void twiddle(float2* y, int k1, int fwd) {
    float2 t1, t;
    sincospif((fwd ? -2.f : 2.f) * k1 / N, &t1.y, &t1.x);
    t = t1;
#pragma unroll
    for (int j = 1; j < R; j++) { y[j] = cuCmulf(y[j], t); t = cuCmulf(t, t1); }
}

// In-place unnormalised FFT (fwd = 1) or inverse FFT (fwd = 0) of the block's lines.
__device__ __forceinline__ void fft_lines(float2* L, int ls, int cols, int fwd) {
    float c[R], s[R];
    roots_r(c, s);
    if (fwd) sub_ffts(L, ls, cols, 1);
    if (R > 1) {
        float2* line = L + (threadIdx.y / R) * ls;
        for (int k1 = threadIdx.x + STRIDE * (threadIdx.y % R); k1 < M; k1 += STRIDE * R) {
            float2 y[R];
#pragma unroll
            for (int j = 0; j < R; j++) y[j] = line[j * M + k1];
            if (fwd) { twiddle(y, k1, 1); dft_r(y, c, s, 1); }
            else     { dft_r(y, c, s, 0); twiddle(y, k1, 0); }
#pragma unroll
            for (int j = 0; j < R; j++) line[j * M + k1] = y[j];
        }
        __syncthreads();
    }
    if (!fwd) sub_ffts(L, ls, cols, 0);
}

// Each line l <- IFFT( a[k] * bl[l] * FFT(line) ), unnormalised; bl may be NULL, conj = 1 uses conj(a * bl).
// FFT, multiply and inverse are one sweep over the block's columns k1 (one thread per column).
__device__ __forceinline__ void conv_lines(float2* L, int ls, int cols, const float2* a, const float2* bl, int conj) {
    float c[R], s[R];
    roots_r(c, s);
    sub_ffts(L, ls, cols, 1);
    const int l = threadIdx.y / R;
    float2* line = L + l * ls;
    const float2 wl = bl ? bl[l] : make_float2(1.f, 0.f);
    for (int k1 = threadIdx.x + STRIDE * (threadIdx.y % R); k1 < M; k1 += STRIDE * R) {
        float2 y[R];
#pragma unroll
        for (int j = 0; j < R; j++) y[j] = line[j * M + k1];
        twiddle(y, k1, 1);
        dft_r(y, c, s, 1);                                   // y[k2] = X[k1 + M k2]
#pragma unroll
        for (int k2 = 0; k2 < R; k2++) {
            const float2 w = cuCmulf(a[k1 + M * k2], wl);
            y[k2] = cuCmulf(y[k2], conj ? cuConjf(w) : w);
        }
        dft_r(y, c, s, 0);
        twiddle(y, k1, 0);
#pragma unroll
        for (int j = 0; j < R; j++) line[j * M + k1] = y[j];
    }
    __syncthreads();
    sub_ffts(L, ls, cols, 0);
}
