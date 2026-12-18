/* lanczos.cu: implementation of lanczos.h
 *
 * Notation follows P. L. Montgomery, "A block Lanczos algorithm for finding
 * dependencies over GF(2)", EUROCRYPT 1995. With M = Mk (N rows, one per
 * Macaulay row, nl columns) the iteration runs on the symmetric N x N matrix
 * A = M M^T. A block vector is an array of N uint64_t, bit j of every word
 * belongs to column j of the block. A 64 x 64 matrix is an array of 64 rows,
 * bit j of row i is entry (i, j); "x . M" is the XOR of the rows of M selected
 * by the bits of x.
 */

#include <time.h>

extern "C"
{

#include "lanczos.h"
#include "dsearch.h"
#include "timing.h"

#define LZ_BLOCK 256       /* threads per block of the matrix kernels */
#define LZ_IP_THREADS 64   /* inner products: one thread per bit */
#define LZ_IP_WORDS 192    /* three 64 x 64 matrices per block */
#define LZ_IP_MAXBLOCK 256 /* partial inner products reduced on the host */
#define LZ_TAB 2048        /* 8 x 256 entries: one 64 x 64 lookup table */
#define LZ_ATTEMPTS 3
#define LZ_RESERVE (64ULL << 20) /* GPU memory left unused */

    /* =======================================================================
     *                              kernels
     * ======================================================================= */

    /* y[r] = XOR of x[idx[t]], ptr[r] <= t < ptr[r+1] */
    __global__ void
    lz_spmv_gather(const uint32_t *const __restrict__ ptr,
                   const uint32_t *const __restrict__ idx,
                   const uint64_t *const __restrict__ x,
                   uint64_t *const __restrict__ y, const uint32_t row_num)
    {
        const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
        if (r >= row_num)
        {
            return;
        }
        uint64_t acc = 0;
        const uint32_t end = ptr[r + 1];
        for (uint32_t t = ptr[r]; t < end; ++t)
        {
            acc ^= x[idx[t]];
        }
        y[r] = acc;
    }

    /* y[idx[t]] ^= x[r], ptr[r] <= t < ptr[r+1]; transposed product when there
     * is no room for the transposed matrix. y must be zero on entry */
    __global__ void
    lz_spmv_scatter(const uint32_t *const __restrict__ ptr,
                    const uint32_t *const __restrict__ idx,
                    const uint64_t *const __restrict__ x,
                    uint64_t *const __restrict__ y, const uint32_t row_num)
    {
        const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
        if (r >= row_num)
        {
            return;
        }
        const uint64_t val = x[r];
        if (!val)
        {
            return;
        }
        const uint32_t end = ptr[r + 1];
        for (uint32_t t = ptr[r]; t < end; ++t)
        {
            atomicXor((unsigned long long *)(y + idx[t]), (unsigned long long)val);
        }
    }

    /* partial products v^T Av, (Av)^T Av and v^T v0 of one block of rows;
     * thread b accumulates row b of each of the three matrices */
    __global__ void
    lz_inner(const uint64_t *const __restrict__ v,
             const uint64_t *const __restrict__ av,
             const uint64_t *const __restrict__ v0,
             uint64_t *const __restrict__ out, const uint32_t row_num,
             const uint32_t chunk)
    {
        const uint32_t b = threadIdx.x;
        const uint32_t begin = blockIdx.x * chunk;
        const uint32_t end = (begin + chunk < row_num) ? begin + chunk : row_num;
        uint64_t vav = 0, va2v = 0, vtv0 = 0;
        for (uint32_t r = begin; r < end; ++r)
        {
            const uint64_t x = v[r], ax = av[r];
            if ((x >> b) & 1ULL)
            {
                vav ^= ax;
                vtv0 ^= v0[r];
            }
            if ((ax >> b) & 1ULL)
            {
                va2v ^= ax;
            }
        }
        uint64_t *const o = out + (uint64_t)blockIdx.x * LZ_IP_WORDS;
        o[b] = vav;
        o[64 + b] = va2v;
        o[128 + b] = vtv0;
    }

    __device__ static __forceinline__ uint64_t
    lz_apply(const uint64_t *const tab, const uint64_t x)
    {
        uint64_t r = 0;
        for (uint32_t b = 0; b < 8; ++b)
        {
            r ^= tab[b * 256 + ((x >> (8 * b)) & 0xFFULL)];
        }
        return r;
    }

    /* x   += v . W
     * v2   = (Av & S) + v . D + v1 . E + v2 . F      (the next block vector) */
    __global__ void
    lz_update(uint64_t *const __restrict__ x,
              const uint64_t *const __restrict__ av,
              const uint64_t *const __restrict__ v,
              const uint64_t *const __restrict__ v1,
              uint64_t *const __restrict__ v2,
              const uint64_t *const __restrict__ tab, const uint64_t S,
              const uint32_t row_num)
    {
        const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
        if (r >= row_num)
        {
            return;
        }
        const uint64_t cur = v[r];
        v2[r] = (av[r] & S) ^ lz_apply(tab, cur) ^
                lz_apply(tab + LZ_TAB, v1[r]) ^
                lz_apply(tab + 2 * LZ_TAB, v2[r]);
        x[r] ^= lz_apply(tab + 3 * LZ_TAB, cur);
    }

    /* =======================================================================
     *                          64 x 64 matrices
     * ======================================================================= */

    static void mat_mul(uint64_t *const c, const uint64_t *const a,
                        const uint64_t *const b)
    {
        uint64_t t[64];
        for (int i = 0; i < 64; ++i)
        {
            uint64_t x = a[i], acc = 0;
            while (x)
            {
                acc ^= b[__builtin_ctzll(x)];
                x &= x - 1;
            }
            t[i] = acc;
        }
        memcpy(c, t, sizeof(t));
    }

    static void mat_table(uint64_t *const tab, const uint64_t *const m)
    {
        for (int b = 0; b < 8; ++b)
        {
            tab[b * 256] = 0;
            for (int val = 1; val < 256; ++val)
            {
                tab[b * 256 + val] =
                    tab[b * 256 + (val & (val - 1))] ^ m[8 * b + __builtin_ctz(val)];
            }
        }
    }

    static bool mat_zero(const uint64_t *const m)
    {
        uint64_t acc = 0;
        for (int i = 0; i < 64; ++i)
        {
            acc |= m[i];
        }
        return !acc;
    }

    static inline void swap_u64(uint64_t *const a, uint64_t *const b)
    {
        const uint64_t t = *a;
        *a = *b;
        *b = t;
    }

    /* choose S (as a bit mask) with S^T T S invertible, preferring the columns
     * which were not used in the previous step, and set Winv to the inverse
     * extended by zero rows and columns (Montgomery, section 8) */
    static uint64_t find_nonsing(const uint64_t *const T, const uint64_t S_prev,
                                 uint64_t *const winv)
    {
        uint64_t left[64], right[64];
        int order[64], num = 0;
        for (int i = 0; i < 64; ++i)
        {
            left[i] = T[i];
            right[i] = 1ULL << i;
            if (!((S_prev >> i) & 1ULL))
            {
                order[num++] = i;
            }
        }
        for (int i = 0; i < 64; ++i)
        {
            if ((S_prev >> i) & 1ULL)
            {
                order[num++] = i;
            }
        }

        uint64_t S = 0;
        for (int j = 0; j < 64; ++j)
        {
            const int c = order[j];
            const uint64_t bit = 1ULL << c;
            for (int k = j; k < 64; ++k)
            {
                if (left[order[k]] & bit)
                {
                    swap_u64(left + c, left + order[k]);
                    swap_u64(right + c, right + order[k]);
                    break;
                }
            }
            if (left[c] & bit)
            {
                S |= bit;
                for (int r = 0; r < 64; ++r)
                {
                    if (r != c && (left[r] & bit))
                    {
                        left[r] ^= left[c];
                        right[r] ^= right[c];
                    }
                }
                continue;
            }
            for (int k = j; k < 64; ++k)
            {
                if (right[order[k]] & bit)
                {
                    swap_u64(left + c, left + order[k]);
                    swap_u64(right + c, right + order[k]);
                    break;
                }
            }
            for (int r = 0; r < 64; ++r)
            {
                if (r != c && (right[r] & bit))
                {
                    left[r] ^= left[c];
                    right[r] ^= right[c];
                }
            }
            left[c] = 0;
            right[c] = 0;
        }
        memcpy(winv, right, sizeof(right));
        return S;
    }

    /* =======================================================================
     *                              the solver
     * ======================================================================= */

    typedef struct
    {
        uint32_t N, nl;
        uint64_t nnz;
        bool has_csc;
        uint32_t *row_ptr, *col_idx; /* M */
        uint32_t *col_ptr, *row_idx; /* M^T, only if it fits */
        uint64_t *t;                 /* nl words: M^T v */
        uint64_t *av, *x, *v0;
        uint64_t *vec[3]; /* v_i, v_{i-1}, v_{i-2} */
        uint64_t *tab, *ip;
        uint64_t *host_ip;
        uint32_t ip_blocks, ip_chunk;
    } LzDev;

    static inline uint32_t lz_grid(const uint32_t n)
    {
        return (n + LZ_BLOCK - 1) / LZ_BLOCK;
    }

    /* y = A x = M (M^T x) */
    static void lz_mul_a(LzDev *const d, const uint64_t *const x,
                         uint64_t *const y)
    {
        if (d->has_csc)
        {
            lz_spmv_gather<<<lz_grid(d->nl), LZ_BLOCK>>>(d->col_ptr, d->row_idx, x, d->t, d->nl);
        }
        else
        {
            CUDA_CHECK(cudaMemset(d->t, 0x0, sizeof(uint64_t) * d->nl));
            lz_spmv_scatter<<<lz_grid(d->N), LZ_BLOCK>>>(d->row_ptr, d->col_idx, x, d->t, d->N);
        }
        CUDA_CHECK(cudaGetLastError());
        lz_spmv_gather<<<lz_grid(d->N), LZ_BLOCK>>>(d->row_ptr, d->col_idx, d->t, y, d->N);
        CUDA_CHECK(cudaGetLastError());
    }

    static void lz_dev_free(LzDev *const d)
    {
        CUDA_CHECK(cudaFree(d->row_ptr));
        CUDA_CHECK(cudaFree(d->col_idx));
        if (d->has_csc)
        {
            CUDA_CHECK(cudaFree(d->col_ptr));
            CUDA_CHECK(cudaFree(d->row_idx));
        }
        CUDA_CHECK(cudaFree(d->t));
        CUDA_CHECK(cudaFree(d->av));
        CUDA_CHECK(cudaFree(d->x));
        CUDA_CHECK(cudaFree(d->v0));
        for (int i = 0; i < 3; ++i)
        {
            CUDA_CHECK(cudaFree(d->vec[i]));
        }
        CUDA_CHECK(cudaFree(d->tab));
        CUDA_CHECK(cudaFree(d->ip));
        free(d->host_ip);
    }

    extern "C++"
    {
        template <typename T>
        static void lz_upload(T **const dst, const T *const src, const uint64_t num)
        {
            CUDA_CHECK(cudaMalloc(dst, sizeof(T) * (num ? num : 1)));
            if (src && num)
            {
                CUDA_CHECK(cudaMemcpy(*dst, src, sizeof(T) * num, cudaMemcpyHostToDevice));
            }
        }
    }

    /* build the sparse matrix Mk from the rows and copy it to the GPU */
    static bool lz_dev_init(LzDev *const d, Macaulay *const mac,
                            const uint64_t nl_num, const bool verbose)
    {
        memset(d, 0, sizeof(LzDev));
        const uint64_t N = mac->eq_num;
        uint64_t nnz = 0;
        uint32_t *const row_ptr = SMALLOC(uint32_t, N + 1);
        for (uint64_t r = 0; r < N; ++r)
        {
            row_ptr[r] = (uint32_t)nnz;
            const MacRow *const row = mac->eqs + r;
            for (uint32_t t = 0; t < row->term_num; ++t)
            { /* the columns of a row are in no particular order */
                nnz += (row->row.s[t] < nl_num);
            }
        }
        if (N >= UINT32_MAX || nl_num >= UINT32_MAX || nnz >= UINT32_MAX)
        {
            PRINTF_ERR_STAMP("[!] Mk is too large for 32-bit indices\n");
            free(row_ptr);
            return false;
        }
        row_ptr[N] = (uint32_t)nnz;
        d->N = N;
        d->nl = nl_num;
        d->nnz = nnz;
        d->ip_chunk = (N + LZ_IP_MAXBLOCK - 1) / LZ_IP_MAXBLOCK;
        if (d->ip_chunk < 64)
        {
            d->ip_chunk = 64;
        }
        d->ip_blocks = (N + d->ip_chunk - 1) / d->ip_chunk;

        const uint64_t vec_mem = 8 * (6 * N + nl_num + 4 * LZ_TAB +
                                      (uint64_t)d->ip_blocks * LZ_IP_WORDS);
        const uint64_t csr_mem = 4 * (N + 1 + nnz);
        const uint64_t csc_mem = 4 * (nl_num + 1 + nnz);
        size_t freemem, totalmem;
        CUDA_CHECK(cudaMemGetInfo(&freemem, &totalmem));
        if (vec_mem + csr_mem + LZ_RESERVE > freemem)
        {
            PRINTF_ERR_STAMP("[!] block Lanczos needs %.0f MB of GPU memory, "
                             "%.0f MB are free\n",
                             (vec_mem + csr_mem + LZ_RESERVE) / MBFLOAT,
                             freemem / MBFLOAT);
            free(row_ptr);
            return false;
        }
        d->has_csc = (vec_mem + csr_mem + csc_mem + LZ_RESERVE <= freemem);
        if (verbose)
        {
            PRINTF_STAMP("\t\tMk: %" PRIu64 " x %" PRIu64 ", %" PRIu64
                         " non-zeros (%.1f per row)\n",
                         N, nl_num, nnz, (double)nnz / N);
            PRINTF_STAMP("\t\tGPU memory: %.1f MB, transposed product: %s\n",
                         (vec_mem + csr_mem + (d->has_csc ? csc_mem : 0)) / MBFLOAT,
                         d->has_csc ? "stored M^T" : "atomic XOR (M^T does not fit)");
        }

        uint32_t *const col_idx = SMALLOC(uint32_t, nnz ? nnz : 1);
        for (uint64_t r = 0; r < N; ++r)
        {
            const MacRow *const row = mac->eqs + r;
            uint32_t pos = row_ptr[r];
            for (uint32_t t = 0; t < row->term_num; ++t)
            {
                if (row->row.s[t] < nl_num)
                {
                    col_idx[pos++] = row->row.s[t];
                }
            }
        }
        lz_upload(&d->row_ptr, row_ptr, N + 1);
        lz_upload(&d->col_idx, col_idx, nnz);

        if (d->has_csc)
        {
            uint32_t *const col_ptr = (uint32_t *)calloc(nl_num + 1, sizeof(uint32_t));
            uint32_t *const row_idx = SMALLOC(uint32_t, nnz ? nnz : 1);
            uint32_t *const next = SMALLOC(uint32_t, nl_num + 1);
            if (!col_ptr)
            {
                EXIT_WITH_MSG("[!] insufficient memory\n");
            }
            for (uint64_t t = 0; t < nnz; ++t)
            {
                ++col_ptr[col_idx[t] + 1];
            }
            for (uint64_t c = 0; c < nl_num; ++c)
            {
                col_ptr[c + 1] += col_ptr[c];
            }
            memcpy(next, col_ptr, sizeof(uint32_t) * (nl_num + 1));
            for (uint64_t r = 0; r < N; ++r)
            {
                for (uint32_t t = row_ptr[r]; t < row_ptr[r + 1]; ++t)
                {
                    row_idx[next[col_idx[t]]++] = r;
                }
            }
            lz_upload(&d->col_ptr, col_ptr, nl_num + 1);
            lz_upload(&d->row_idx, row_idx, nnz);
            free(col_ptr);
            free(row_idx);
            free(next);
        }
        free(col_idx);
        free(row_ptr);

        const uint64_t *const none = NULL;
        lz_upload(&d->t, none, nl_num);
        lz_upload(&d->av, none, N);
        lz_upload(&d->x, none, N);
        lz_upload(&d->v0, none, N);
        for (int i = 0; i < 3; ++i)
        {
            lz_upload(&d->vec[i], none, N);
        }
        lz_upload(&d->tab, none, 4 * LZ_TAB);
        lz_upload(&d->ip, none, (uint64_t)d->ip_blocks * LZ_IP_WORDS);
        d->host_ip = SMALLOC(uint64_t, (uint64_t)d->ip_blocks *LZ_IP_WORDS);
        return true;
    }

    static double lz_now(void)
    {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }

    static uint64_t lz_rand64(void)
    {
        uint64_t r = 0;
        for (int i = 0; i < 4; ++i)
        {
            r = (r << 16) ^ (uint64_t)(rand() >> 7);
        }
        return r;
    }

    /* run the iteration from a random start. On success z holds the pairs
     * (x - y, v_m) of every row, 2N words */
    static bool lz_iterate(LzDev *const d, uint64_t *const z, const bool verbose)
    {
        const uint32_t N = d->N;
        uint64_t *const y = SMALLOC(uint64_t, N);
        uint64_t *const host = SMALLOC(uint64_t, N);
        uint64_t *const htab = SMALLOC(uint64_t, 4 * LZ_TAB);
        for (uint32_t r = 0; r < N; ++r)
        {
            y[r] = lz_rand64();
        }

        uint64_t *v = d->vec[0], *v1 = d->vec[1], *v2 = d->vec[2];
        CUDA_CHECK(cudaMemcpy(d->av, y, sizeof(uint64_t) * N, cudaMemcpyHostToDevice));
        lz_mul_a(d, d->av, d->v0); /* v0 = A y */
        CUDA_CHECK(cudaMemcpy(v, d->v0, sizeof(uint64_t) * N, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemset(v1, 0x0, sizeof(uint64_t) * N));
        CUDA_CHECK(cudaMemset(v2, 0x0, sizeof(uint64_t) * N));
        CUDA_CHECK(cudaMemset(d->x, 0x0, sizeof(uint64_t) * N));

        uint64_t winv1[64] = {0}, winv2[64] = {0}; /* Winv_{i-1}, Winv_{i-2} */
        uint64_t vav1[64] = {0}, g1[64] = {0};     /* of step i-1 */
        uint64_t S1 = ~0ULL;

        const uint64_t max_iter = d->nl / 60 + 200;
        const uint64_t expected = d->nl / 63 + 1;
        const double start = lz_now();
        double report = start;
        uint64_t iter = 0, lost = 0; /* lost: steps with unused columns */
        bool ok = false;

        while (iter <= max_iter)
        {
            lz_mul_a(d, v, d->av);
            lz_inner<<<d->ip_blocks, LZ_IP_THREADS>>>(v, d->av, d->v0, d->ip, N, d->ip_chunk);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(d->host_ip, d->ip,
                                  sizeof(uint64_t) * d->ip_blocks * LZ_IP_WORDS,
                                  cudaMemcpyDeviceToHost));
            uint64_t ip[LZ_IP_WORDS] = {0};
            for (uint32_t b = 0; b < d->ip_blocks; ++b)
            {
                for (int w = 0; w < LZ_IP_WORDS; ++w)
                {
                    ip[w] ^= d->host_ip[(uint64_t)b * LZ_IP_WORDS + w];
                }
            }
            const uint64_t *const vav = ip, *const va2v = ip + 64, *const vtv0 = ip + 128;
            if (mat_zero(vav))
            {
                ok = true;
                break;
            }

            uint64_t winv[64];
            const uint64_t S = find_nonsing(vav, S1, winv);
            /* The recurrence assumes S_i | S_{i-1} covers all 64 columns. This
             * regularly fails in the last few steps, once the Krylov space is
             * nearly used up, which does no harm. The rank of A is not known in
             * advance, so those steps cannot be told apart from an early
             * breakdown by their number. Carry on until v^T A v vanishes: the
             * caller checks every kernel vector and starts again if there is
             * none, and max_iter bounds a run which was lost */
            lost += ((S | S1) != ~0ULL);

            uint64_t g[64], D[64], E[64], F[64], W[64], tmp[64], vavS[64];
            for (int i = 0; i < 64; ++i)
            {
                vavS[i] = vav[i] & S;
                g[i] = (va2v[i] & S) ^ vav[i];
            }
            /* D = I + Winv_i g */
            mat_mul(D, winv, g);
            for (int i = 0; i < 64; ++i)
            {
                D[i] ^= 1ULL << i;
            }
            /* E = Winv_{i-1} (vav S S^T) */
            mat_mul(E, winv1, vavS);
            /* F = Winv_{i-2} (I + vav_{i-1} Winv_{i-1}) g_{i-1} S S^T */
            mat_mul(tmp, vav1, winv1);
            for (int i = 0; i < 64; ++i)
            {
                tmp[i] ^= 1ULL << i;
            }
            mat_mul(tmp, winv2, tmp);
            mat_mul(F, tmp, g1);
            for (int i = 0; i < 64; ++i)
            {
                F[i] &= S;
            }
            /* x += v_i Winv_i (v_i^T v_0) */
            mat_mul(W, winv, vtv0);

            mat_table(htab, D);
            mat_table(htab + LZ_TAB, E);
            mat_table(htab + 2 * LZ_TAB, F);
            mat_table(htab + 3 * LZ_TAB, W);
            CUDA_CHECK(cudaMemcpy(d->tab, htab, sizeof(uint64_t) * 4 * LZ_TAB, cudaMemcpyHostToDevice));
            lz_update<<<lz_grid(N), LZ_BLOCK>>>(d->x, d->av, v, v1, v2, d->tab, S, N);
            CUDA_CHECK(cudaGetLastError());

            /* v_{i+1} was written over v_{i-2} */
            uint64_t *const next = v2;
            v2 = v1;
            v1 = v;
            v = next;
            memcpy(winv2, winv1, sizeof(winv));
            memcpy(winv1, winv, sizeof(winv));
            memcpy(vav1, vav, sizeof(uint64_t) * 64);
            memcpy(g1, g, sizeof(g));
            S1 = S;
            ++iter;

            if (verbose && lz_now() - report > 30.0)
            {
                report = lz_now();
                const double per = (report - start) / iter;
                PRINTF_STAMP("\t\titeration %" PRIu64 " of about %" PRIu64
                             ", %.1f ms each, about %.0f s left\n",
                             iter, expected, 1e3 * per,
                             (expected > iter) ? per * (expected - iter) : 0.0);
            }
        }

        if (ok)
        {
            CUDA_CHECK(cudaMemcpy(host, d->x, sizeof(uint64_t) * N, cudaMemcpyDeviceToHost));
            for (uint32_t r = 0; r < N; ++r)
            {
                z[2ULL * r] = host[r] ^ y[r];
            }
            CUDA_CHECK(cudaMemcpy(host, v, sizeof(uint64_t) * N, cudaMemcpyDeviceToHost));
            for (uint32_t r = 0; r < N; ++r)
            {
                z[2ULL * r + 1] = host[r];
            }
            if (verbose)
            {
                PRINTF_STAMP("\t\t%" PRIu64 " iterations in %.2f s, %" PRIu64
                             " with unused columns\n",
                             iter, lz_now() - start, lost);
            }
        }
        else if (iter > max_iter)
        {
            PRINTF_ERR_STAMP("\t\t[!] block Lanczos did not terminate\n");
        }

        free(y);
        free(host);
        free(htab);
        return ok;
    }

    /* =======================================================================
     *                  from (x - y, v_m) to kernel vectors
     * ======================================================================= */

    typedef struct
    {
        uint64_t w[2];
    } u128;

    static inline bool bit128(const u128 *const a, const int i)
    {
        return (a->w[i >> 6] >> (i & 63)) & 1ULL;
    }

    /* reduced row echelon form of a set of 128-bit rows, built incrementally */
    typedef struct
    {
        u128 row[128];
        bool used[128]; /* row[p] has pivot p */
    } Basis128;

    static void basis_add(Basis128 *const b, u128 v)
    {
        for (int p = 0; p < 128; ++p)
        {
            if (b->used[p] && bit128(&v, p))
            {
                v.w[0] ^= b->row[p].w[0];
                v.w[1] ^= b->row[p].w[1];
            }
        }
        if (!(v.w[0] | v.w[1]))
        {
            return;
        }
        const int p = v.w[0] ? __builtin_ctzll(v.w[0]) : 64 + __builtin_ctzll(v.w[1]);
        for (int q = 0; q < 128; ++q)
        {
            if (b->used[q] && bit128(&b->row[q], p))
            {
                b->row[q].w[0] ^= v.w[0];
                b->row[q].w[1] ^= v.w[1];
            }
        }
        b->row[p] = v;
        b->used[p] = true;
    }

    /* find at most 64 independent combinations w of the columns of z with
     * M^T w = 0; they become the columns of ker (N words). Returns the number */
    static uint32_t lz_kernel(Macaulay *const mac, const uint64_t nl_num,
                              const uint64_t *const z, uint64_t *const ker)
    {
        const uint64_t N = mac->eq_num;
        u128 *const U = (u128 *)calloc(nl_num ? nl_num : 1, sizeof(u128));
        if (!U)
        {
            EXIT_WITH_MSG("[!] insufficient memory\n");
        }
        for (uint64_t r = 0; r < N; ++r)
        {
            const MacRow *const row = mac->eqs + r;
            for (uint32_t t = 0; t < row->term_num; ++t)
            {
                if (row->row.s[t] >= nl_num)
                {
                    continue;
                }
                U[row->row.s[t]].w[0] ^= z[2 * r];
                U[row->row.s[t]].w[1] ^= z[2 * r + 1];
            }
        }
        Basis128 con;
        memset(&con, 0, sizeof(con));
        for (uint64_t c = 0; c < nl_num; ++c)
        {
            basis_add(&con, U[c]);
        }
        free(U);

        /* one null space vector per free column f: bit f plus the pivots of the
         * rows which contain f */
        u128 combo[128];
        int combo_num = 0;
        for (int f = 0; f < 128; ++f)
        {
            if (con.used[f])
            {
                continue;
            }
            u128 c = {{0, 0}};
            c.w[f >> 6] |= 1ULL << (f & 63);
            for (int p = 0; p < 128; ++p)
            {
                if (con.used[p] && bit128(&con.row[p], f))
                {
                    c.w[p >> 6] |= 1ULL << (p & 63);
                }
            }
            combo[combo_num++] = c;
        }

        /* columns of W = Z combo; keep an independent set */
        u128 *const W = SMALLOC(u128, N);
        Basis128 span;
        memset(&span, 0, sizeof(span));
        for (uint64_t r = 0; r < N; ++r)
        {
            u128 w = {{0, 0}};
            for (int j = 0; j < combo_num; ++j)
            {
                const uint64_t p = (z[2 * r] & combo[j].w[0]) ^ (z[2 * r + 1] & combo[j].w[1]);
                w.w[j >> 6] |= (uint64_t)__builtin_parityll(p) << (j & 63);
            }
            W[r] = w;
            basis_add(&span, w);
        }
        /* the pivot columns of the row space index independent columns */
        int pick[64];
        uint32_t num = 0;
        for (int p = 0; p < 128 && num < 64; ++p)
        {
            if (span.used[p])
            {
                pick[num++] = p;
            }
        }
        for (uint64_t r = 0; r < N; ++r)
        {
            uint64_t word = 0;
            for (uint32_t j = 0; j < num; ++j)
            {
                word |= (uint64_t)bit128(&W[r], pick[j]) << j;
            }
            ker[r] = word;
        }
        free(W);
        return num;
    }

    /* turn kernel vectors into polynomials: p_j = sum of the rows selected by
     * bit j of ker. The non-linear part must vanish */
    static RMac *lz_polys(Macaulay *const mac, const uint64_t nl_num,
                          const uint64_t lt_num, const uint64_t *const ker,
                          const uint32_t num, uint32_t *const indep)
    {
        const uint64_t term_num = nl_num + lt_num;
        uint64_t *const sum = (uint64_t *)calloc(term_num, sizeof(uint64_t));
        if (!sum)
        {
            EXIT_WITH_MSG("[!] insufficient memory\n");
        }
        for (uint64_t r = 0; r < mac->eq_num; ++r)
        {
            if (!ker[r])
            {
                continue;
            }
            const MacRow *const row = mac->eqs + r;
            for (uint32_t t = 0; t < row->term_num; ++t)
            {
                sum[row->row.s[t]] ^= ker[r];
            }
        }
        for (uint64_t c = 0; c < nl_num; ++c)
        {
            if (sum[c])
            {
                EXIT_WITH_MSG("[!] block Lanczos produced a vector outside the kernel\n");
            }
        }

        RMac *const out = rmac_create(num, lt_num);
        for (uint64_t c = 0; c < lt_num; ++c)
        {
            uint64_t x = sum[nl_num + c];
            while (x)
            {
                const int j = __builtin_ctzll(x);
                x &= x - 1;
                rmac_row(out, j)[c >> 6] |= 1ULL << (63 - (c & 63));
            }
        }
        free(sum);

        /* zero the polynomials which depend on earlier ones */
        const uint64_t slots = out->slot_num;
        uint64_t *const work = SMALLOC(uint64_t, slots *(num ? num : 1));
        uint64_t *const lead = SMALLOC(uint64_t, num ? num : 1);
        *indep = 0;
        for (uint32_t i = 0; i < num; ++i)
        {
            uint64_t *const w = work + slots * (*indep);
            memcpy(w, rmac_row(out, i), slots * sizeof(uint64_t));
            for (uint32_t k = 0; k < *indep; ++k)
            {
                if ((w[lead[k] >> 6] >> (63 - (lead[k] & 63))) & 1ULL)
                {
                    for (uint64_t s = 0; s < slots; ++s)
                    {
                        w[s] ^= work[slots * k + s];
                    }
                }
            }
            uint64_t s = 0;
            while (s < slots && !w[s])
            {
                ++s;
            }
            if (s == slots)
            {
                memset(rmac_row(out, i), 0, slots * sizeof(uint64_t));
                continue;
            }
            lead[(*indep)++] = 64 * s + __builtin_clzll(w[s]);
        }
        free(work);
        free(lead);
        return out;
    }

    __host__ RMac *
    lanczos_subsys(Macaulay *mac, const uint64_t nl_num, const uint64_t lt_num,
                   const uint64_t want_num, const bool verbose)
    {
        if (mac->eq_num < nl_num + 64)
        {
            PRINTF_ERR_STAMP("[!] Mk has %" PRIu64 " rows and %" PRIu64
                             " columns, the left kernel may be too small\n",
                             mac->eq_num, nl_num);
        }

        LzDev dev;
        tm_start(TM_LZ_SETUP);
        const bool ready = lz_dev_init(&dev, mac, nl_num, verbose);
        tm_stop(TM_LZ_SETUP);
        if (!ready)
        {
            return NULL;
        }

        const uint64_t N = mac->eq_num;
        uint64_t *const z = SMALLOC(uint64_t, 2 * N);
        uint64_t *const ker = SMALLOC(uint64_t, N);
        RMac *best = NULL;
        uint32_t best_num = 0;

        /* one run gives at most 64 polynomials. If more are wanted, keep the
         * independent ones of several runs, each from a new random start */
        const bool many = (want_num > 64);
        PolySet *const all = many ? polyset_create(want_num + 64, lt_num) : NULL;
        const int attempts = many ? (int)(LZ_ATTEMPTS + (want_num + 31) / 32) : LZ_ATTEMPTS;
        int stalled = 0; /* runs in a row which added nothing */

        for (int attempt = 0; attempt < attempts && stalled < LZ_ATTEMPTS &&
                              (many ? all->num < want_num : (!best || best_num < want_num));
             ++attempt)
        {
            tm_start(TM_LANCZOS);
            const bool ok = lz_iterate(&dev, z, verbose);
            CUDA_CHECK(cudaDeviceSynchronize());
            tm_stop(TM_LANCZOS);
            if (!ok)
            {
                ++stalled;
                continue;
            }
            tm_start(TM_POLY);
            const uint32_t num = lz_kernel(mac, nl_num, z, ker);
            uint32_t indep = 0;
            RMac *const polys = num ? lz_polys(mac, nl_num, lt_num, ker, num, &indep) : NULL;
            tm_stop(TM_POLY);
            if (verbose)
            {
                PRINTF_STAMP("\t\tkernel vectors: %" PRIu32 ", independent polynomials: %" PRIu32 "\n",
                             num, indep);
            }
            if (many)
            {
                const uint64_t before = all->num;
                for (uint32_t i = 0; polys && i < num; ++i)
                {
                    polyset_add(all, polys, i, 0);
                }
                stalled = (all->num > before) ? 0 : stalled + 1;
                if (verbose)
                {
                    PRINTF_STAMP("\t\trun %d: %" PRIu64 " of %" PRIu64 " polynomials\n",
                                 attempt + 1, all->num, want_num);
                }
                if (polys)
                {
                    rmac_free(polys);
                }
                continue;
            }
            stalled = 0;
            if (polys && (!best || indep > best_num))
            {
                if (best)
                {
                    rmac_free(best);
                }
                best = polys;
                best_num = indep;
            }
            else if (polys)
            {
                rmac_free(polys);
            }
        }

        free(z);
        free(ker);
        lz_dev_free(&dev);
        if (many)
        {
            if (all->num)
            {
                best = rmac_create(all->num, lt_num);
                for (uint64_t i = 0; i < all->num; ++i)
                {
                    memcpy(rmac_row(best, i), all->rows + i * all->slots,
                           all->slots * sizeof(uint64_t));
                }
            }
            polyset_free(all);
        }
        return best;
    }

} /* extern "C" */
