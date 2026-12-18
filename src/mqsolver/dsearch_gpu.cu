/* dsearch_gpu.cu: implementation of dsearch_gpu.h
 *
 * The scheme is the one of the search for d = 1 (graycode.cu): the values of the
 * system and of its partial derivatives live on the GPU, the variables of the
 * kernel are enumerated in Gray code order, and every step updates the tables by
 * XORs, with the constant derivative of order D at the top.
 *
 * What differs is the size of the linear system: N columns (several hundred) of
 * one bit per equation, which one thread cannot hold in registers. A thread
 * block therefore works on one assignment at a time. Column c belongs to thread
 * c % DSG_THREADS, both for the table updates and for the elimination. The
 * elimination is the column-wise one of gc_check_lsys: for every pivot column
 * its owner chooses a pivot row among the unused rows and publishes the rows to
 * clear, then every thread updates its own later columns. The owner of the next
 * column publishes its pivot in the same step, so one __syncthreads() per column
 * is enough. An assignment is a candidate if the constant column has no bit in
 * an unused row, i.e. the system does not imply 1 = 0. The host then solves the
 * candidates (dsearch_check).
 */

#include <time.h>

extern "C"
{

#include "cuda_util.h"
#include "dsearch_gpu.h"
#include "mq_math.h"

/* threads of a block, i.e. threads which share one linear system */
#ifndef DSG_THREADS
#define DSG_THREADS 128
#endif

#define DSG_NONE 0xFFFFFFFFU
#define DSG_MAX_TF 16        /* a launch must stay short */
#define DSG_DEFAULT_TF 10    /* variables enumerated by a thread block */
#define DSG_DEFAULT_KF 6     /* log2 of the thread blocks per launch */
#define DSG_DEFAULT_MBCAP 1024

    /* shared memory of a block: the linear system (word w of column c at
     * w * N + c), the used rows, two pivot masks and their pivot rows */
    extern __shared__ uint32_t dsg_smem[];

    static size_t dsg_smem_size(const uint32_t N, const uint32_t W)
    {
        return ((size_t)W * N + 3 * (size_t)W + 2) * sizeof(uint32_t);
    }

    __device__ static __forceinline__ uint32_t dsg_ctz(const uint32_t x)
    {
        return __clz(__brev(x));
    }

    /* choose the pivot of column c and publish it in buffer b */
    __device__ static __forceinline__ void
    dsg_pivot(const uint32_t *const __restrict__ sys,
              uint32_t *const __restrict__ used,
              uint32_t *const __restrict__ mask,
              uint32_t *const __restrict__ piv, const uint32_t N,
              const uint32_t W, const uint32_t c, const uint32_t b)
    {
        uint32_t p = DSG_NONE;
        for (uint32_t w = 0; w < W; ++w)
        {
            const uint32_t x = sys[w * N + c] & ~used[w];
            if (x)
            {
                p = 32 * w + dsg_ctz(x);
                used[w] |= 0x1U << (p & 31);
                break;
            }
        }

        if (DSG_NONE != p)
        { /* all other rows with a bit in this column get the pivot row added */
            for (uint32_t w = 0; w < W; ++w)
            {
                const uint32_t bit = (w == (p >> 5)) ? (0x1U << (p & 31)) : 0x0U;
                mask[b * W + w] = sys[w * N + c] ^ bit;
            }
        }
        piv[b] = p;
    }

    /* the first column >= start which belongs to thread t */
    __device__ static __forceinline__ uint32_t
    dsg_first(const uint32_t start, const uint32_t t, const uint32_t threads)
    {
        return (t >= start) ? t : t + ((start - t + threads - 1) / threads) * threads;
    }

    /* the Gray code step number count: XOR every derivative into the one below,
     * for the columns of this thread */
    __device__ static __forceinline__ void
    dsg_update(uint32_t *const __restrict__ data,
               const uint32_t *const __restrict__ top, const DsLayout &L,
               const uint32_t t, const uint32_t threads, const uint32_t count)
    {
        uint32_t idx[DS_MAX_DEG];
        const uint32_t pcount = __popc(count);
        const uint32_t bound = (pcount > L.D) ? L.D : pcount;

        idx[0] = dsg_ctz(count);
        for (uint32_t i = 1; i < bound; ++i)
        {
            idx[i] = dsg_ctz(count >> (idx[i - 1] + 1)) + idx[i - 1] + 1;
        }

        for (uint32_t o = bound; o >= 1; --o)
        {
            /* position of the derivatives of order o and o - 1 */
            uint32_t src_entry = 0;
            for (uint32_t i = 0; i < o; ++i)
            {
                src_entry += binom_le5(idx[i], i + 1);
            }
            const uint32_t dst_entry = src_entry - binom_le5(idx[o - 1], o);

            const uint32_t scnt = L.cnt[o];
            const uint32_t dcnt = L.cnt[o - 1];
            const uint32_t sfirst = L.N - scnt;
            const uint32_t dfirst = L.N - dcnt;
            const uint32_t *const src =
                ((o == L.D) ? top : data + L.off[o]) + (size_t)src_entry * scnt * L.W;
            uint32_t *const dst = data + L.off[o - 1] + (size_t)dst_entry * dcnt * L.W;

            for (uint32_t c = dsg_first(sfirst, t, threads); c < L.N; c += threads)
            {
                for (uint32_t w = 0; w < L.W; ++w)
                {
                    dst[w * dcnt + c - dfirst] ^= src[w * scnt + c - sfirst];
                }
            }
        }
    }

    /* function: dsearch_kernel
     * usage: thread block b enumerates the 2^tf assignments of the variables
     *      y_0 .. y_{tf-1} while y_tf .. are the bits of b
     * arguments:
     *      1) tables: block_words words per thread block
     *      2) top: the derivatives of order D
     *      3) L: layout
     *      4) mb: mb[0] counts the candidates, followed from mb[2] on by pairs
     *              (block, step of the Gray code)
     *      5) mbcap: pairs which fit
     */
    __global__ void
    dsearch_kernel(uint32_t *const __restrict__ tables,
                   const uint32_t *const __restrict__ top, const DsLayout L,
                   uint32_t *const __restrict__ mb, const uint32_t mbcap)
    {
        const uint32_t N = L.N;
        const uint32_t W = L.W;
        const uint32_t t = threadIdx.x;
        const uint32_t threads = blockDim.x;

        uint32_t *const sys = dsg_smem;
        uint32_t *const used = sys + (size_t)W * N;
        uint32_t *const mask = used + W;
        uint32_t *const piv = mask + 2 * W;

        /* the table of order 0, the system itself, comes first */
        uint32_t *const data = tables + (size_t)blockIdx.x * L.block_words;
        const uint32_t steps = 0x1U << L.tf;

        for (uint32_t count = 0; count < steps;)
        {
            /* elimination destroys the system, so it works on a copy */
            for (uint32_t c = t; c < N; c += threads)
            {
                for (uint32_t w = 0; w < W; ++w)
                {
                    sys[w * N + c] = data[w * N + c];
                }
            }
            if (0 == t)
            {
                for (uint32_t w = 0; w < W; ++w)
                {
                    used[w] = 0x0U;
                }
                dsg_pivot(sys, used, mask, piv, N, W, 0, 0);
            }
            __syncthreads();

            uint32_t next = t; /* first own column after the pivot column */
            for (uint32_t i = 0; i + 1 < N; ++i)
            {
                const uint32_t b = i & 0x1U;
                const uint32_t p = piv[b];
                while (next <= i)
                {
                    next += threads;
                }

                if (DSG_NONE != p)
                {
                    const uint32_t pw = p >> 5;
                    const uint32_t pb = p & 31;
                    for (uint32_t c = next; c < N; c += threads)
                    {
                        if ((sys[pw * N + c] >> pb) & 0x1U)
                        {
                            for (uint32_t w = 0; w < W; ++w)
                            {
                                sys[w * N + c] ^= mask[b * W + w];
                            }
                        }
                    }
                }

                /* column i + 1 is final now; the constant column N - 1 has
                 * no pivot */
                if (i + 2 < N && (i + 1) % threads == t)
                {
                    dsg_pivot(sys, used, mask, piv, N, W, i + 1, b ^ 0x1U);
                }
                __syncthreads();
            }

            if ((N - 1) % threads == t)
            {
                uint32_t bad = 0x0U;
                for (uint32_t w = 0; w < W; ++w)
                {
                    bad |= sys[w * N + N - 1] & ~used[w];
                }
                if (!bad)
                {
                    const uint32_t slot = atomicAdd(mb, 1);
                    if (slot < mbcap)
                    {
                        mb[2 + 2 * slot] = blockIdx.x;
                        mb[3 + 2 * slot] = count;
                    }
                }
            }
            /* the used rows must not be cleared before the check is done */
            __syncthreads();

            if (++count < steps)
            {
                dsg_update(data, top, L, t, threads, count);
            }
        }
    }

    static double dsg_wall(void)
    {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return ts.tv_sec + ts.tv_nsec * 1e-9;
    }

    bool dsearch_gpu(DSearch *s, uint32_t kfnum, uint64_t sfnum, uint64_t mbcap,
                     uint64_t thread_num, bool verbose, bool *solution,
                     bool *found)
    {
        *found = false;

        DsLayout L;
        dsearch_layout(s, 0, &L);
        const uint32_t v = L.v;

        /* the linear system must fit the shared memory of one block */
        const size_t smem = dsg_smem_size(L.N, L.W);
        int dev = 0;
        int smem_max = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaDeviceGetAttribute(&smem_max,
                                          cudaDevAttrMaxSharedMemoryPerBlockOptin,
                                          dev));
        if (smem > (size_t)smem_max)
        {
            PRINTF_ERR_STAMP("\t\t[!] a linear system needs %.1f KB of shared memory"
                             " per thread block, the GPU has %.1f KB\n",
                             smem / 1024.0, smem_max / 1024.0);
            return false;
        }
        CUDA_CHECK(cudaFuncSetAttribute((const void *)dsearch_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        (int)smem));

        /* split v = tf + kf + sf and make the tables fit the free memory */
        uint32_t kf = kfnum ? kfnum : DSG_DEFAULT_KF;
        kf = MIN(kf, v);
        uint32_t tf;
        if (sfnum)
        {
            tf = (sfnum < v - kf) ? v - kf - (uint32_t)sfnum : 0;
        }
        else
        {
            tf = MIN(DSG_DEFAULT_TF, v - kf);
        }
        tf = MIN(tf, DSG_MAX_TF);

        if (0 == mbcap)
        {
            mbcap = DSG_DEFAULT_MBCAP;
        }
        mbcap = MIN(mbcap, 1ULL << 20);
        const size_t mb_size = (2 + 2 * mbcap) * sizeof(uint32_t);

        size_t freemem, totalmem;
        CUDA_CHECK(cudaMemGetInfo(&freemem, &totalmem));
        const double budget = 0.85 * (double)freemem;
        for (;;)
        {
            dsearch_layout(s, tf, &L);
            const double need = mb_size + 4.0 * L.top_words +
                                4.0 * (double)(1ULL << kf) * (double)L.block_words;
            if (L.block_words != UINT64_MAX && need <= budget)
            {
                break;
            }
            if (kf > 5)
            { /* fewer thread blocks */
                --kf;
            }
            else if (tf > 4)
            { /* smaller tables */
                --tf;
            }
            else if (kf)
            {
                --kf;
            }
            else if (tf)
            {
                --tf;
            }
            else
            {
                PRINTF_ERR_STAMP("\t\t[!] insufficient GPU memory for the search\n");
                return false;
            }
        }
        const uint32_t sf = v - kf - tf;
        if (sf >= 48)
        {
            PRINTF_ERR_STAMP("\t\t[!] the GPU search would need 2^%" PRIu32
                             " launches\n",
                             sf);
            return false;
        }
        if ((kfnum && kf != MIN(kfnum, v)) || (sfnum && sf != sfnum))
        {
            PRINTF_STAMP("\t\tadjusted the requested split: kf = %" PRIu32 ", sf = %" PRIu32
                         "\n",
                         kf, sf);
        }
        if (sf && tf < 8)
        {
            PRINTF_ERR_STAMP("\t\t[!] only 2^%" PRIu32 " assignments per thread block"
                             " (--kf_var, --sub_fvar or GPU memory), so preparing the"
                             " launches on the CPU may dominate the search time\n",
                             tf);
        }

        const uint32_t blocks = 0x1U << kf;
        const size_t table_size = (size_t)blocks * L.block_words * sizeof(uint32_t);
        const size_t top_size = L.top_words * sizeof(uint32_t);
        if (verbose)
        {
            PRINTF_STAMP("\t\t2^%" PRIu32 " assignments per thread block, 2^%" PRIu32
                         " thread blocks of %d threads, 2^%" PRIu32 " launches\n",
                         tf, kf, DSG_THREADS, sf);
            PRINTF_STAMP("\t\tshared memory per block: %.1f KB, Gray code tables:"
                         " %.2f MB, mailbox: %" PRIu64 " candidates\n",
                         smem / 1024.0, (table_size + top_size) / MBFLOAT, mbcap);
        }

        uint32_t *host_tables = NULL, *host_top = NULL, *host_mb = NULL;
        uint32_t *dev_tables = NULL, *dev_top = NULL, *dev_mb = NULL;
        host_tables = SMALLOC(uint32_t, table_size / sizeof(uint32_t));
        host_top = SMALLOC(uint32_t, L.top_words + 1);
        CUDA_CHECK(cudaMallocHost(&host_mb, mb_size));
        CUDA_CHECK(cudaMalloc(&dev_tables, table_size));
        CUDA_CHECK(cudaMalloc(&dev_top, top_size ? top_size : sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dev_mb, mb_size));

        const double start = dsg_wall();
        double report = start;
        uint64_t candidates = 0, lost = 0;
        const uint64_t launches = 1ULL << sf;

        dsearch_tables(s, &L, kf, 0, thread_num, host_tables, host_top);
        if (top_size)
        {
            CUDA_CHECK(cudaMemcpy(dev_top, host_top, top_size, cudaMemcpyHostToDevice));
        }

        uint64_t sfval;
        for (sfval = 0; sfval < launches && !*found; ++sfval)
        {
            CUDA_CHECK(cudaMemcpy(dev_tables, host_tables, table_size,
                                  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dev_mb, 0, 2 * sizeof(uint32_t)));
            dsearch_kernel<<<blocks, DSG_THREADS, smem>>>(dev_tables, dev_top, L,
                                                          dev_mb, (uint32_t)mbcap);
            CUDA_CHECK(cudaPeekAtLastError());

            /* prepare the next launch while the GPU is busy */
            if (sfval + 1 < launches)
            {
                dsearch_tables(s, &L, kf, sfval + 1, thread_num, host_tables, NULL);
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaMemcpy(host_mb, dev_mb, 2 * sizeof(uint32_t),
                                  cudaMemcpyDeviceToHost));
            const uint64_t num = host_mb[0];
            const uint64_t kept = MIN(num, mbcap);
            candidates += num;
            lost += num - kept;
            if (kept)
            {
                CUDA_CHECK(cudaMemcpy(host_mb, dev_mb,
                                      (2 + 2 * kept) * sizeof(uint32_t),
                                      cudaMemcpyDeviceToHost));
                for (uint64_t i = 0; i < kept && !*found; ++i)
                {
                    const uint64_t block = host_mb[2 + 2 * i];
                    const uint32_t step = host_mb[3 + 2 * i];
                    const uint64_t y = (step ^ (step >> 1)) | (block << tf) |
                                       (sfval << (tf + kf));
                    *found = dsearch_check(s, y, solution);
                }
            }

            const double now = dsg_wall();
            if (verbose && !*found && sfval + 1 < launches &&
                (0 == sfval || now - report > 30.0))
            {
                report = now;
                PRINTF_STAMP("\t\t%" PRIu64 " of %" PRIu64 " launches searched in"
                             " %.1f s, at most %.0f s left\n",
                             sfval + 1, launches, now - start,
                             (now - start) / (sfval + 1) * (launches - sfval - 1));
            }
        }

        if (verbose)
        {
            PRINTF_STAMP("\t\tfinished %" PRIu64 " of %" PRIu64 " launches, 2^%" PRIu32
                         " assignments each, in %.2f s; %" PRIu64 " candidates\n",
                         sfval, launches, tf + kf, dsg_wall() - start, candidates);
        }
        if (lost && !*found)
        {
            PRINTF_ERR_STAMP("\t\t[!] %" PRIu64 " candidates did not fit the mailbox"
                             " and were not checked; use more polynomials or a larger"
                             " --mailbox_size\n",
                             lost);
        }
        if (dsearch_skipped(s))
        {
            PRINTF_ERR_STAMP("\t\t[!] %" PRIu64 " candidates had too many free"
                             " variables to be checked; more polynomials are needed\n",
                             dsearch_skipped(s));
        }

        free(host_tables);
        free(host_top);
        CUDA_CHECK(cudaFreeHost(host_mb));
        CUDA_CHECK(cudaFree(dev_tables));
        CUDA_CHECK(cudaFree(dev_top));
        CUDA_CHECK(cudaFree(dev_mb));
        return true;
    }

} /* extern "C" */
