// shift_fft_fused.cu -- ShiftFFT.S / Sadj (shift_fft_fused.py): object c [nb, N, N] -> detector
// [nb, nz, n], one axis per pass (x along rows, then y along columns).  Tables from shift_fft_fused.py.
//
// m = 1 (shift only), per axis:  first n samples of IFFT( ph * FFT(c) ) / N              (phase_pass)
// m != 1 (shift + magnification), per axis, chirp-z (Bluestein):
//   u = fftshift( pre * FFT(c) / N )                                                      (spectrum_pass)
//   out[t] = post[t] * sum_p u[p] h[p + t], a correlation done with FFTs of length NL     (chirp_pass)
// The adjoints (adj = 1) run the same passes backwards with conjugated tables.
//
// Derivatives (mix_rows, mix_cols): every term is a y factor times an x factor times an object spectrum
// C_i = FFT2(c_i), so with up to 3 inputs
//   rows:    out_o = x part of S applied to sum_i tx[i][o] * C_i      C_i [N, N] or [nb, N, N]
//   columns: out   = y part of S applied to sum_i ty[i] * in_i        in_i [nb, N, n]
// The inputs are spectra along the pass axis already, so the sums are formed while loading and the
// pass goes on with the inverse FFT (m = 1, tables include ph) or the chirp correlation (m != 1, tables
// include pre).
//
// Compile with -DFFT_L=NL besides fft_lines.cuh's defines.
#define LPB_R 1
#define LPB_C 2
#include "fft_lines.cuh"

enum { NL = FFT_L };

// cuFFTDx types for the chirp passes: length NL, one line per block.
#define FFT_L_TYPE(dir)                                                                                 \
    decltype(cufftdx::Block() + cufftdx::Size<FFT_L>() + cufftdx::Type<cufftdx::fft_type::c2c>() +      \
             cufftdx::Direction<cufftdx::fft_direction::dir>() + cufftdx::Precision<float>() +          \
             cufftdx::FFTsPerBlock<1>() + cufftdx::SM<SM_VER>())
typedef FFT_L_TYPE(forward) FFT_L_FWD;
typedef FFT_L_TYPE(inverse) FFT_L_INV;
enum { EPT_L = FFT_L_FWD::elements_per_thread, STRIDE_L = FFT_L_FWD::stride, L_THREADS = FFT_L_FWD::max_threads_per_block };
static_assert(!FFT_L_FWD::requires_workspace, "FFT_L must be native in cuFFTDx");
static_assert(EPT_L * STRIDE_L == NL && FFT_L_FWD::storage_size == EPT_L, "unexpected cuFFTDx layout");

__device__ __forceinline__ void fft_l(fft_value* v, int fwd) {
    fft_value* scratch = (fft_value*)smem;
    __syncthreads();
    if (fwd) FFT_L_FWD().execute(v, scratch); else FFT_L_INV().execute(v, scratch);
    __syncthreads();
}

// ---- plain CUDA C from here
__device__ __forceinline__ int fshift(int k) { return k < N / 2 ? k + N / 2 : k - N / 2; }

// m = 1, one axis: each line <- first nout samples of IFFT( tab * FFT(first nin samples / N) ).
__device__ __forceinline__ void phase_pass(View in, int nin, View out, int nout, const float2* tab, int nlines,
                                           int cols, int adj) {
    const int lpb = cols ? LPB_C : LPB_R, ls = line_stride(N, lpb, cols);
    const int b = blockIdx.y, l0 = blockIdx.x * lpb;
    int l, e;
    for (int i = thread_id(); i < lpb * N; i += block_threads()) {
        line_elem(i, N, lpb, cols, &l, &e);
        smem[l * ls + e] = l0 + l < nlines && e < nin ? cscale(1.f / N, *at(in, b, l0 + l, e)) : zero2();
    }
    __syncthreads();
    conv_lines(smem, ls, cols, tab + (size_t)b * N, NULL, adj);
    for (int i = thread_id(); i < lpb * nout; i += block_threads()) {
        line_elem(i, nout, lpb, cols, &l, &e);
        if (l0 + l < nlines) *at(out, b, l0 + l, e) = smem[l * ls + e];
    }
}

// m != 1, first half.  S: line <- fftshift( pre * FFT(line / N) ).  Sadj: the reverse (unscaled).
__device__ __forceinline__ void spectrum_pass(View in, View out, const float2* pre, int nlines, int cols, int adj) {
    const int lpb = cols ? LPB_C : LPB_R, ls = line_stride(N, lpb, cols);
    const int b = blockIdx.y, l0 = blockIdx.x * lpb;
    int l, e;
    for (int i = thread_id(); i < lpb * N; i += block_threads()) {
        line_elem(i, N, lpb, cols, &l, &e);
        float2 v = zero2();
        if (l0 + l < nlines) v = adj ? *at(in, b, l0 + l, fshift(e)) : cscale(1.f / N, *at(in, b, l0 + l, e));
        smem[l * ls + e] = v;
    }
    __syncthreads();
    if (!adj) fft_lines(smem, ls, cols, 1);
    for (int i = thread_id(); i < lpb * N; i += block_threads()) {
        line_elem(i, N, lpb, cols, &l, &e);
        const float2 w = pre[(size_t)b * N + e];
        smem[l * ls + e] = cuCmulf(smem[l * ls + e], adj ? cuConjf(w) : w);
    }
    __syncthreads();
    if (adj) fft_lines(smem, ls, cols, 0);
    for (int i = thread_id(); i < lpb * N; i += block_threads()) {
        line_elem(i, N, lpb, cols, &l, &e);
        if (l0 + l < nlines) *at(out, b, l0 + l, adj ? e : fshift(e)) = smem[l * ls + e];
    }
}

// Kernels for the row and column versions (they differ in the cuFFTDx type and thread count).
__global__ void __launch_bounds__(ROW_THREADS)
phase_rows(View in, int nin, View out, int nout, const float2* tab, int nlines, int adj) {
    phase_pass(in, nin, out, nout, tab, nlines, 0, adj);
}
__global__ void __launch_bounds__(COL_THREADS)
phase_cols(View in, int nin, View out, int nout, const float2* tab, int nlines, int adj) {
    phase_pass(in, nin, out, nout, tab, nlines, 1, adj);
}
__global__ void __launch_bounds__(ROW_THREADS) spectrum_rows(View in, View out, const float2* pre, int nlines, int adj) {
    spectrum_pass(in, out, pre, nlines, 0, adj);
}
__global__ void __launch_bounds__(COL_THREADS) spectrum_cols(View in, View out, const float2* pre, int nlines, int adj) {
    spectrum_pass(in, out, pre, nlines, 1, adj);
}

// m != 1, second half, one line per block: smem[0, nin) -> smem[0, nout).  S: out[t] = sum_p in[p] h[p + t]
// (inverse FFTs, hh = FFT(h) / NL); Sadj: the adjoint (forward FFTs, conj(hh)).  FFTs of length NL,
// zero-padded.  hh: this image's row.
__device__ __forceinline__ void chirp_line(int nin, int nout, const float2* hh, int adj) {
    __syncthreads();
    fft_value v[EPT_L];
#pragma unroll
    for (int i = 0; i < EPT_L; i++) {
        const int k = threadIdx.x + i * STRIDE_L;
        const float2 a = k < nin ? smem[k] : zero2();
        v[i] = fft_value{a.x, a.y};
    }
    fft_l(v, adj);
#pragma unroll
    for (int i = 0; i < EPT_L; i++) {
        const float2 w = hh[threadIdx.x + i * STRIDE_L];
        const float2 a = cuCmulf(make_float2(v[i].x, v[i].y), adj ? cuConjf(w) : w);
        v[i] = fft_value{a.x, a.y};
    }
    fft_l(v, adj);
#pragma unroll
    for (int i = 0; i < EPT_L; i++) {
        const int k = threadIdx.x + i * STRIDE_L;
        if (k < nout) smem[k] = make_float2(v[i].x, v[i].y);
    }
    __syncthreads();
}

// S: line <- post * chirp(line).  Sadj: line <- chirp(conj(post) * line / N).
__global__ void __launch_bounds__(L_THREADS)
chirp_pass(View in, int nin, View out, int nout, const float2* post, const float2* hh, int adj) {
    const int b = blockIdx.y, l = blockIdx.x;
    for (int e = thread_id(); e < nin; e += block_threads()) {
        float2 v = *at(in, b, l, e);
        if (adj) v = cuCmulf(cscale(1.f / N, v), cuConjf(post[(size_t)b * nin + e]));
        smem[e] = v;
    }
    chirp_line(nin, nout, hh + (size_t)b * NL, adj);
    for (int e = thread_id(); e < nout; e += block_threads())
        *at(out, b, l, e) = adj ? smem[e] : cuCmulf(smem[e], post[(size_t)b * nout + e]);
}

// ---- Derivatives, m = 1.  One pass: ko groups of lines (group o at smem + o * gs), each filled with
// sum_i t[i][o] * in_i / N and inverse transformed.
enum { KMAX = 3 };
typedef struct { View v[KMAX]; } Views;
typedef struct { const float2* t[KMAX][KMAX]; } Tabs;      // t[i][o]: [nb, N] or NULL (= 0)

__device__ __forceinline__ void mix_pass(Views in, Views out, int nout, Tabs tab, int nlines, int gs, int cols,
                                         int ki, int ko) {
    const int lpb = cols ? LPB_C : LPB_R, ls = line_stride(N, lpb, cols);
    const int b = blockIdx.y, l0 = blockIdx.x * lpb;
    int l, e;
    for (int i = thread_id(); i < lpb * N; i += block_threads()) {
        line_elem(i, N, lpb, cols, &l, &e);
        float2 x[KMAX];
#pragma unroll
        for (int g = 0; g < ki; g++) x[g] = l0 + l < nlines ? *at(in.v[g], b, l0 + l, e) : zero2();
#pragma unroll
        for (int o = 0; o < ko; o++) {
            float2 z = zero2();
#pragma unroll
            for (int g = 0; g < ki; g++)
                if (tab.t[g][o]) z = cuCaddf(z, cuCmulf(tab.t[g][o][(size_t)b * N + e], x[g]));
            smem[o * gs + l * ls + e] = cscale(1.f / N, z);
        }
    }
    __syncthreads();
#pragma unroll
    for (int o = 0; o < ko; o++) fft_lines(smem + o * gs, ls, cols, 0);
#pragma unroll
    for (int o = 0; o < ko; o++)
        for (int i = thread_id(); i < lpb * nout; i += block_threads()) {
            line_elem(i, nout, lpb, cols, &l, &e);
            if (l0 + l < nlines) *at(out.v[o], b, l0 + l, e) = smem[o * gs + l * ls + e];
        }
}

// One kernel per number of inputs, so that the loops over inputs have constant bounds (a runtime count
// puts Views / Tabs in local memory, ~1.5x slower).  Rows: K inputs -> K outputs; columns: K -> 1.
#define MIX_KERNELS(K)                                                                                  \
    __global__ void __launch_bounds__(ROW_THREADS) mix_rows_##K(Views in, Views out, Tabs tab, int n, int gs) { \
        mix_pass(in, out, n, tab, N, gs, 0, K, K);                                                      \
    }                                                                                                   \
    __global__ void __launch_bounds__(COL_THREADS) mix_cols_##K(Views in, Views out, Tabs tab, int nz, int n,   \
                                                                int gs) {                               \
        mix_pass(in, out, nz, tab, n, gs, 1, K, 1);                                                     \
    }
MIX_KERNELS(1)   // S
MIX_KERNELS(2)   // dS
MIX_KERNELS(3)   // d2S

// ---- Derivatives, m != 1, one line per block.  For each output o: line <- post * chirp( fftshift( sum_i
// t[i][o] * in_i / N ) ), the spectrum pass of S with the sum in place of FFT(line).
__device__ __forceinline__ void chirp_mix(Views in, Views out, int nout, Tabs tab, const float2* post,
                                          const float2* hh, int ki, int ko) {
    const int b = blockIdx.y, l = blockIdx.x;
#pragma unroll
    for (int o = 0; o < ko; o++) {
        __syncthreads();                                         // smem is free again
        for (int e = thread_id(); e < N; e += block_threads()) {
            const int q = fshift(e);
            float2 z = zero2();
#pragma unroll
            for (int g = 0; g < ki; g++)
                if (tab.t[g][o]) z = cuCaddf(z, cuCmulf(tab.t[g][o][(size_t)b * N + q], *at(in.v[g], b, l, q)));
            smem[e] = cscale(1.f / N, z);
        }
        chirp_line(N, nout, hh + (size_t)b * NL, 0);
        for (int e = thread_id(); e < nout; e += block_threads())
            *at(out.v[o], b, l, e) = cuCmulf(smem[e], post[(size_t)b * nout + e]);
    }
}
#define CHIRP_MIX_KERNEL(KI, KO)                                                                        \
    __global__ void __launch_bounds__(L_THREADS) chirp_mix_##KI##KO(Views in, Views out, int nout, Tabs tab, \
                                                                    const float2* post, const float2* hh) { \
        chirp_mix(in, out, nout, tab, post, hh, KI, KO);                                                \
    }
CHIRP_MIX_KERNEL(1, 1)   // S from a spectrum
CHIRP_MIX_KERNEL(2, 2)   // dS rows
CHIRP_MIX_KERNEL(2, 1)   // dS columns
CHIRP_MIX_KERNEL(3, 3)   // d2S rows
CHIRP_MIX_KERNEL(3, 1)   // d2S columns

// ---- entry points.  c and the Sadj output [nb, N, N]; tmp [nb, N, n]; detector [nb, nz, n].
static size_t row_smem, col_smem, l_smem;

static void prepare(void) {
    row_smem = pass_smem(N, LPB_R, 0, FFT_ROW_FWD::shared_memory_size);
    col_smem = pass_smem(N, LPB_C, 1, FFT_COL_FWD::shared_memory_size);
    l_smem = pass_smem(NL, 1, 0, FFT_L_FWD::shared_memory_size);
    allow_smem((const void*)phase_rows, row_smem);
    allow_smem((const void*)phase_cols, col_smem);
    allow_smem((const void*)spectrum_rows, row_smem);
    allow_smem((const void*)spectrum_cols, col_smem);
    allow_smem((const void*)chirp_pass, l_smem);
}
static dim3 grid(int nlines, int lpb, int nb) { return dim3((nlines + lpb - 1) / lpb, nb); }

// m = 1; phx, phy [nb, N].
extern "C" int S_unit(float2* c, float2* tmp, float2* out, int n, int nz, const float2* phx, const float2* phy,
                      int nb, cudaStream_t s) {
    prepare();
    phase_rows<<<grid(N, LPB_R, nb), FFT_ROW_FWD::block_dim, row_smem, s>>>(
        rows_of(c, N, N), N, rows_of(tmp, N, n), n, phx, N, 0);
    phase_cols<<<grid(n, LPB_C, nb), FFT_COL_FWD::block_dim, col_smem, s>>>(
        cols_of(tmp, N, n), N, cols_of(out, nz, n), nz, phy, n, 0);
    return (int)cudaGetLastError();
}

extern "C" int Sadj_unit(float2* g, float2* tmp, float2* out, int n, int nz, const float2* phx, const float2* phy,
                         int nb, cudaStream_t s) {
    prepare();
    phase_cols<<<grid(n, LPB_C, nb), FFT_COL_FWD::block_dim, col_smem, s>>>(
        cols_of(g, nz, n), nz, cols_of(tmp, N, n), N, phy, n, 1);
    phase_rows<<<grid(N, LPB_R, nb), FFT_ROW_FWD::block_dim, row_smem, s>>>(
        rows_of(tmp, N, n), n, rows_of(out, N, N), N, phx, N, 1);
    return (int)cudaGetLastError();
}

// m != 1; pre [nb, N], post [nb, n] (x) / [nb, nz] (y), hh [nb, NL].  big [nb, N, N] holds the x spectrum.
extern "C" int S_chirp(float2* c, float2* tmp, float2* big, float2* out, int n, int nz, const float2* prex,
                       const float2* postx, const float2* hhx, const float2* prey, const float2* posty,
                       const float2* hhy, int nb, cudaStream_t s) {
    prepare();
    spectrum_rows<<<grid(N, LPB_R, nb), FFT_ROW_FWD::block_dim, row_smem, s>>>(
        rows_of(c, N, N), rows_of(big, N, N), prex, N, 0);
    chirp_pass<<<dim3(N, nb), FFT_L_FWD::block_dim, l_smem, s>>>(
        rows_of(big, N, N), N, rows_of(tmp, N, n), n, postx, hhx, 0);
    spectrum_cols<<<grid(n, LPB_C, nb), FFT_COL_FWD::block_dim, col_smem, s>>>(
        cols_of(tmp, N, n), cols_of(tmp, N, n), prey, n, 0);
    chirp_pass<<<dim3(n, nb), FFT_L_FWD::block_dim, l_smem, s>>>(
        cols_of(tmp, N, n), N, cols_of(out, nz, n), nz, posty, hhy, 0);
    return (int)cudaGetLastError();
}

// out [nb, N, N] doubles as the x spectrum.
extern "C" int Sadj_chirp(float2* g, float2* tmp, float2* out, int n, int nz, const float2* prex,
                          const float2* postx, const float2* hhx, const float2* prey, const float2* posty,
                          const float2* hhy, int nb, cudaStream_t s) {
    prepare();
    chirp_pass<<<dim3(n, nb), FFT_L_FWD::block_dim, l_smem, s>>>(
        cols_of(g, nz, n), nz, cols_of(tmp, N, n), N, posty, hhy, 1);
    spectrum_cols<<<grid(n, LPB_C, nb), FFT_COL_FWD::block_dim, col_smem, s>>>(
        cols_of(tmp, N, n), cols_of(tmp, N, n), prey, n, 1);
    chirp_pass<<<dim3(N, nb), FFT_L_FWD::block_dim, l_smem, s>>>(
        rows_of(tmp, N, n), n, rows_of(out, N, N), N, postx, hhx, 1);
    spectrum_rows<<<grid(N, LPB_R, nb), FFT_ROW_FWD::block_dim, row_smem, s>>>(
        rows_of(out, N, N), rows_of(out, N, N), prex, N, 1);
    return (int)cudaGetLastError();
}

// Derivatives, row pass: spectra c_i [nb, N, N] (shared = 1: [N, N], one object for all images) ->
// out_o [nb, N, n]; tables t_io [nb, N].  chirp = 1 (m != 1): also postx [nb, n], hhx [nb, NL].
extern "C" int mix_rows(int k, int chirp, int shared, float2* c0, float2* c1, float2* c2, float2* o0, float2* o1,
                        float2* o2, const float2* t00, const float2* t01, const float2* t02, const float2* t10,
                        const float2* t11, const float2* t12, const float2* t20, const float2* t21,
                        const float2* t22, const float2* post, const float2* hh, int n, int nb, cudaStream_t s) {
    Views in = {{rows_of(c0, N, N), rows_of(c1, N, N), rows_of(c2, N, N)}};
    Views out = {{rows_of(o0, N, n), rows_of(o1, N, n), rows_of(o2, N, n)}};
    if (shared)
        for (int g = 0; g < KMAX; g++) in.v[g].img = 0;
    Tabs tab = {{{t00, t01, t02}, {t10, t11, t12}, {t20, t21, t22}}};
    prepare();
    if (chirp) {
        const void* kernels[] = {(const void*)chirp_mix_11, (const void*)chirp_mix_22, (const void*)chirp_mix_33};
        void* args[] = {&in, &out, &n, &tab, &post, &hh};
        allow_smem(kernels[k - 1], l_smem);
        cudaLaunchKernel(kernels[k - 1], dim3(N, nb), FFT_L_FWD::block_dim, args, l_smem, s);
    } else {
        const void* kernels[] = {(const void*)mix_rows_1, (const void*)mix_rows_2, (const void*)mix_rows_3};
        int gs = (int)(row_smem / sizeof(float2));
        void* args[] = {&in, &out, &tab, &n, &gs};
        allow_smem(kernels[k - 1], k * row_smem);
        cudaLaunchKernel(kernels[k - 1], grid(N, LPB_R, nb), FFT_ROW_FWD::block_dim, args, k * row_smem, s);
    }
    return (int)cudaGetLastError();
}

// Column pass: in_i [nb, N, n] -> out [nb, nz, n]; tables t_i [nb, N]; chirp = 1: posty [nb, nz], hhy [nb, NL].
extern "C" int mix_cols(int k, int chirp, float2* i0, float2* i1, float2* i2, float2* o, const float2* t0,
                        const float2* t1, const float2* t2, const float2* post, const float2* hh, int n, int nz,
                        int nb, cudaStream_t s) {
    Views in = {{cols_of(i0, N, n), cols_of(i1, N, n), cols_of(i2, N, n)}};
    Views out = {{cols_of(o, nz, n)}};
    Tabs tab = {{{t0}, {t1}, {t2}}};
    prepare();
    if (chirp) {
        const void* kernels[] = {(const void*)chirp_mix_11, (const void*)chirp_mix_21, (const void*)chirp_mix_31};
        void* args[] = {&in, &out, &nz, &tab, &post, &hh};
        allow_smem(kernels[k - 1], l_smem);
        cudaLaunchKernel(kernels[k - 1], dim3(n, nb), FFT_L_FWD::block_dim, args, l_smem, s);
    } else {
        const void* kernels[] = {(const void*)mix_cols_1, (const void*)mix_cols_2, (const void*)mix_cols_3};
        int gs = (int)(col_smem / sizeof(float2));
        void* args[] = {&in, &out, &tab, &nz, &n, &gs};
        allow_smem(kernels[k - 1], col_smem);
        cudaLaunchKernel(kernels[k - 1], grid(n, LPB_C, nb), FFT_COL_FWD::block_dim, args, col_smem, s);
    }
    return (int)cudaGetLastError();
}
