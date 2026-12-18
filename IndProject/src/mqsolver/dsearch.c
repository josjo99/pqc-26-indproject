/* dsearch.c: implementation of dsearch.h
 *
 * Notation: k kept variables x, v = n - k enumerated variables y = x_k ..
 * The linear system of an assignment holds the polynomials from preprocessing,
 * the original equations and the multiples x^b f_i with 1 <= |b| <= d - 2 of the
 * latter (Algorithm 1 of the paper: Mac_{<=d} of the specialised system). If
 * these are more than needed, random combinations of them replace them.
 * Every equation is written as sum_a g_a(y) x^a over the kept monomials x^a
 * with |a| <= d, where deg g_a <= D - |a|. The g_a of all equations are held
 * bit-sliced: one bit per equation, `words` words per coefficient.
 *
 * Enumeration is a depth first walk which fixes y_{v-1}, then y_{v-2}, ...
 * Each node derives the coefficients of its two children from its own, so the
 * work per assignment does not grow with v.
 */

#include "dsearch.h"

#include <pthread.h>
#include <time.h>

#include "mq_math.h"

#define MAX_DEG 5
#define MAX_V 64
#define MAX_MONO 8192  /* kept monomials of degree <= d */
#define MAX_NULLITY 20 /* free variables which are still enumerated */

/* ===========================================================================
 *                          the set of polynomials
 * ===========================================================================
 */

PolySet *polyset_create(uint64_t cap, uint64_t lt_num)
{
    PolySet *const ps = SMALLOC(PolySet, 1);
    ps->lt_num = lt_num;
    ps->slots = (lt_num + 63) / 64;
    ps->cap = cap;
    ps->num = 0;
    ps->rows = SMALLOC(uint64_t, cap * ps->slots + 1);
    ps->basis = SMALLOC(uint64_t, cap * ps->slots + 1);
    ps->lead = SMALLOC(uint64_t, cap + 1);
    return ps;
}

void polyset_free(PolySet *ps)
{
    if (ps)
    {
        free(ps->rows);
        free(ps->basis);
        free(ps->lead);
        free(ps);
    }
}

bool polyset_add(PolySet *ps, RMac *sys, uint64_t ridx, uint64_t start)
{
    if (ps->num >= ps->cap)
    {
        return false;
    }

    const uint64_t *const src = rmac_row(sys, ridx);
    uint64_t *const row = ps->rows + ps->num * ps->slots;
    const uint64_t shift = start % 64;
    for (uint64_t w = 0; w < ps->slots; ++w)
    {
        const uint64_t s = start / 64 + w;
        uint64_t x = src[s] << shift;
        if (shift && s + 1 < sys->slot_num)
        {
            x |= src[s + 1] >> (64 - shift);
        }
        row[w] = x;
    }
    if (ps->lt_num % 64)
    {
        row[ps->slots - 1] &= ~0ULL << (64 - ps->lt_num % 64);
    }

    uint64_t *const red = ps->basis + ps->num * ps->slots;
    memcpy(red, row, ps->slots * sizeof(uint64_t));
    for (uint64_t i = 0; i < ps->num; ++i)
    {
        const uint64_t c = ps->lead[i];
        if ((red[c >> 6] >> (63 - (c & 63))) & 1ULL)
        {
            const uint64_t *const b = ps->basis + i * ps->slots;
            for (uint64_t w = c >> 6; w < ps->slots; ++w)
            {
                red[w] ^= b[w];
            }
        }
    }
    for (uint64_t w = 0; w < ps->slots; ++w)
    {
        if (red[w])
        {
            ps->lead[ps->num++] = 64 * w + __builtin_clzll(red[w]);
            return true;
        }
    }
    return false;
}

/* ===========================================================================
 *                              problem setup
 * ===========================================================================
 */

typedef struct Worker Worker;
typedef struct DSearch Search;

struct DSearch
{
    uint32_t v, k, d, D;
    uint64_t eq_num, var_num, term_num;
    uint32_t E;     /* equations per linear system, see combine_equations */
    uint32_t mults; /* multipliers x^b with |b| <= d - 2, including 1 */
    uint32_t words; /* words per coefficient: E bits */
    uint32_t N;     /* kept monomials of degree <= d */
    uint32_t rw;    /* words per row of a linear system: N bits */

    /* kept monomials are grouped by their degree j = 0 .. d */
    uint32_t tdeg[MAX_DEG];  /* degree of g_a in y: D - j */
    uint32_t count[MAX_DEG]; /* binom(k, j) */
    uint32_t col[MAX_DEG];   /* first column of the group; degree d comes first,
                              * the constant is the last column N - 1 */

    /* monomials in y_0 .. y_{w-1} of degree <= t */
    uint64_t size[MAX_V + 1][MAX_DEG + 1];
    /* embed[w][t][i]: position in layout (w, t) of monomial i of (w, t-1) */
    uint32_t *embed[MAX_V + 1][MAX_DEG + 1];

    uint64_t *root[MAX_DEG]; /* the coefficients before any y is fixed */

    /* the original equations, bit-sliced, for checking solutions */
    uint32_t owords;
    uint64_t *orig; /* term_num coefficients of owords words */

    /* shared state of the worker threads */
    uint32_t split; /* variables fixed by the task number */
    uint64_t task_num;
    uint64_t next_task, done_task, leaves, skipped;
    int found;
    bool verbose;
    bool *solution;
    pthread_mutex_t lock;
    double start, report;

    /* state of the GPU search */
    Worker *check;       /* solves single assignments */
    Worker *prefix;      /* fixes the variables of the host loop */
    uint32_t prefix_num; /* number of those variables */
    uint32_t prefix_ok;  /* how many of them are cached */
    uint64_t prefix_val;
    uint64_t *level[MAX_V + 1][MAX_DEG]; /* coefficients after i of them */
    Worker *gen;                         /* workers which write the tables */
    uint32_t gen_num;
};

struct Worker
{
    Search *s;
    uint32_t id;
    uint64_t *scratch[MAX_V + 1][MAX_DEG]; /* coefficients with w variables left */
    uint64_t *rows;                        /* 64 rows of the linear system */
    uint64_t *piv;                         /* N pivot rows */
    uint8_t *have;
    uint64_t *sol; /* a solution of the linear system, rw words */
    bool *full;    /* var_num values */
    uint64_t y;    /* current assignment of y */
    uint64_t leaves, skipped;
};

static double wall(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* position of the monomial with variables vars[0 .. len) (ascending) in the
 * layout (w, t): first the monomials without y_{w-1}, then y_{w-1} times the
 * layout (w-1, t-1) */
static uint64_t ypos(const Search *s, uint32_t w, uint32_t t,
                     const uint32_t *vars, uint32_t len)
{
    uint64_t pos = 0;
    while (w)
    {
        if (len && vars[len - 1] == w - 1)
        {
            pos += s->size[w - 1][t];
            --t;
            --len;
        }
        --w;
    }
    assert(0 == len);
    return pos;
}

static void build_layout(Search *s)
{
    for (uint32_t w = 0; w <= s->v; ++w)
    {
        for (uint32_t t = 0; t <= s->D; ++t)
        {
            s->size[w][t] = (0 == w || 0 == t) ? 1 : s->size[w - 1][t] + s->size[w - 1][t - 1];
            s->embed[w][t] = NULL;
        }
    }
    for (uint32_t w = 0; w <= s->v; ++w)
    {
        for (uint32_t t = 1; t <= s->D; ++t)
        {
            const uint64_t num = s->size[w][t - 1];
            uint32_t *const map = SMALLOC(uint32_t, num);
            if (0 == w)
            {
                map[0] = 0;
            }
            else
            {
                const uint64_t low = s->size[w - 1][t - 1];
                memcpy(map, s->embed[w - 1][t], low * sizeof(uint32_t));
                if (t >= 2)
                { /* y_{w-1} * layout (w-1, t-2) */
                    for (uint64_t i = low; i < num; ++i)
                    {
                        map[i] = s->size[w - 1][t] + s->embed[w - 1][t - 1][i - low];
                    }
                }
            }
            s->embed[w][t] = map;
        }
    }
}

/* flip the coefficient of x^(kept) y^(rest) in equation e of the root */
static void root_flip(Search *s, const uint32_t *vars, const uint32_t len,
                      const uint32_t e)
{
    uint32_t j = 0;
    uint64_t rank = 0;
    while (j < len && vars[j] < s->k)
    {
        rank += binom(vars[j], j + 1);
        ++j;
    }
    assert(j <= s->d);

    uint32_t yv[MAX_DEG];
    for (uint32_t i = j; i < len; ++i)
    {
        yv[i - j] = vars[i] - s->k;
    }
    const uint64_t p = ypos(s, s->v, s->tdeg[j], yv, len - j);
    s->root[j][(p * s->count[j] + rank) * s->words + e / 64] ^= 1ULL << (e % 64);
}

/* next subset of {0 .. n-1} of size len in colex order */
static bool next_subset(uint32_t *v, const uint32_t len, const uint32_t n)
{
    for (uint32_t i = 0; i < len; ++i)
    {
        const uint32_t upper = (i + 1 < len) ? v[i + 1] : n;
        if (v[i] + 1 < upper)
        {
            ++v[i];
            for (uint32_t j = 0; j < i; ++j)
            {
                v[j] = j;
            }
            return true;
        }
    }
    return false;
}

static void build_root(Search *s, const bool *sys, const PolySet *ps,
                       const uint64_t *l_indices)
{
    for (uint32_t j = 0; j <= s->d; ++j)
    {
        const uint64_t num = s->size[s->v][s->tdeg[j]] * s->count[j] * s->words;
        s->root[j] = (uint64_t *)calloc(num, sizeof(uint64_t));
        if (NULL == s->root[j])
        {
            EXIT_WITH_MSG("[!] insufficient memory\n");
        }
    }

    /* polynomials: walk the Macaulay columns, highest degree first, and
     * count those with at most d kept variables */
    uint64_t col = 0, lpos = 0;
    for (int64_t len = s->D; len >= 0; --len)
    {
        uint32_t vars[MAX_DEG] = {0, 1, 2, 3, 4};
        do
        {
            uint32_t kept = 0;
            while (kept < (uint32_t)len && vars[kept] < s->k)
            {
                ++kept;
            }
            if (kept <= s->d)
            {
                assert(lpos < ps->lt_num && l_indices[lpos] == col);
                for (uint64_t e = 0; e < ps->num; ++e)
                {
                    if ((ps->rows[e * ps->slots + (lpos >> 6)] >> (63 - (lpos & 63))) & 1ULL)
                    {
                        root_flip(s, vars, len, e);
                    }
                }
                ++lpos;
            }
            ++col;
        } while (len && next_subset(vars, len, s->var_num));
    }
    assert(lpos == ps->lt_num);

    /* the original equations follow the polynomials */
    uint64_t t = 0;
    for (int len = 2; len >= 0; --len)
    {
        uint32_t vars[MAX_DEG] = {0, 1, 2, 3, 4};
        do
        {
            for (uint64_t i = 0; i < s->eq_num; ++i)
            {
                if (sys[i * s->term_num + t])
                {
                    root_flip(s, vars, len, ps->num + i);
                    s->orig[t * s->owords + i / 64] |= 1ULL << (i % 64);
                }
            }
            ++t;
        } while (len && next_subset(vars, len, s->var_num));
    }
    assert(t == s->term_num);

    /* the multiples x^b f_i with 1 <= |b| <= d - 2 follow the equations */
    uint64_t e = ps->num + s->eq_num;
    for (uint32_t blen = 1; blen + 2 <= s->d; ++blen)
    {
        uint32_t b[MAX_DEG] = {0, 1, 2, 3, 4};
        do
        {
            t = 0;
            for (int len = 2; len >= 0; --len)
            {
                uint32_t vars[MAX_DEG] = {0, 1, 2, 3, 4};
                do
                {
                    /* x^b times the term: the union of the variables */
                    uint32_t u[MAX_DEG];
                    uint32_t ulen = 0, i = 0, j = 0;
                    while (i < blen || j < (uint32_t)len)
                    {
                        if (j >= (uint32_t)len || (i < blen && b[i] < vars[j]))
                        {
                            u[ulen++] = b[i++];
                        }
                        else
                        {
                            i += (i < blen && b[i] == vars[j]);
                            u[ulen++] = vars[j++];
                        }
                    }
                    for (uint64_t q = 0; q < s->eq_num; ++q)
                    {
                        if (sys[q * s->term_num + t])
                        {
                            root_flip(s, u, ulen, e + q);
                        }
                    }
                    ++t;
                } while (len && next_subset(vars, len, s->var_num));
            }
            e += s->eq_num;
        } while (next_subset(b, blen, s->k));
    }
    assert(e == s->E);
}

#define COMBINE_BYTES 64 /* equations / 8 which share one set of tables */

/* function: combine_equations
 * usage: replace the E equations by M < E random linear combinations of them,
 *      where M exceeds N + v + 32. The linear system of one assignment has rank
 *      r <= N and keeps its row space unless a random M x r matrix has rank
 *      below r, which has probability at most 2^{r - M} <= 2^{-(v + 32)}. Over
 *      all assignments, the solutions therefore stay the same except with
 *      probability about 2^{-32}, while the systems become smaller
 */
static void combine_equations(Search *s)
{
    const uint32_t M = (s->N + s->v + 32 + 31) / 32 * 32;
    if (s->E <= M)
    {
        return;
    }
    const uint32_t words = (M + 63) / 64;
    const uint32_t bytes = (s->E + 7) / 8;

    uint64_t *out[MAX_DEG];
    for (uint32_t j = 0; j <= s->d; ++j)
    {
        const uint64_t num = s->size[s->v][s->tdeg[j]] * s->count[j];
        out[j] = (uint64_t *)calloc(num * words, sizeof(uint64_t));
        if (NULL == out[j])
        {
            EXIT_WITH_MSG("[!] insufficient memory\n");
        }
    }

    /* tab[b][x]: the combinations of the equations selected by x in byte b */
    uint64_t *const tab = SMALLOC(uint64_t, (uint64_t)COMBINE_BYTES * 256 * words);
    uint64_t state = 0x243F6A8885A308D3ULL;
    for (uint32_t start = 0; start < bytes; start += COMBINE_BYTES)
    {
        const uint32_t chunk = (bytes - start < COMBINE_BYTES) ? bytes - start : COMBINE_BYTES;
        for (uint32_t b = 0; b < chunk; ++b)
        {
            uint64_t *const t = tab + (uint64_t)b * 256 * words;
            memset(t, 0, words * sizeof(uint64_t));
            for (uint32_t bit = 0; bit < 8; ++bit)
            {
                for (uint32_t w = 0; w < words; ++w)
                { /* splitmix64 */
                    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    z ^= z >> 31;
                    if (64 * w + 64 > M)
                    {
                        z &= (1ULL << (M % 64)) - 1;
                    }
                    for (uint32_t x = 0; x < (1U << bit); ++x)
                    {
                        t[(uint64_t)(x | (1U << bit)) * words + w] = t[(uint64_t)x * words + w] ^ z;
                    }
                }
            }
        }

        for (uint32_t j = 0; j <= s->d; ++j)
        {
            const uint64_t num = s->size[s->v][s->tdeg[j]] * s->count[j];
            for (uint64_t i = 0; i < num; ++i)
            {
                const uint64_t *const in = s->root[j] + i * s->words;
                uint64_t *const dst = out[j] + i * words;
                for (uint32_t b = 0; b < chunk; ++b)
                {
                    const uint32_t pos = start + b;
                    const uint32_t x = (in[pos / 8] >> (8 * (pos % 8))) & 0xFF;
                    if (x)
                    {
                        const uint64_t *const src = tab + ((uint64_t)b * 256 + x) * words;
                        for (uint32_t w = 0; w < words; ++w)
                        {
                            dst[w] ^= src[w];
                        }
                    }
                }
            }
        }
    }
    free(tab);

    for (uint32_t j = 0; j <= s->d; ++j)
    {
        free(s->root[j]);
        s->root[j] = out[j];
    }
    if (s->verbose)
    {
        PRINTF_STAMP("\t\tsearching %" PRIu32 " random combinations of the equations\n", M);
    }
    s->E = M;
    s->words = words;
}

/* ===========================================================================
 *                          one assignment of y
 * ===========================================================================
 */

/* does x satisfy every original equation? */
static bool check_solution(const Search *s, const bool *x)
{
    uint32_t on[256];
    uint32_t on_num = 0;
    for (uint32_t i = 0; i < s->var_num; ++i)
    {
        if (x[i])
        {
            on[on_num++] = i;
        }
    }

    for (uint32_t w = 0; w < s->owords; ++w)
    {
        const uint64_t quad = binom(s->var_num, 2);
        uint64_t acc = s->orig[(s->term_num - 1) * s->owords + w];
        for (uint32_t i = 0; i < on_num; ++i)
        {
            acc ^= s->orig[(quad + on[i]) * s->owords + w];
            const uint64_t base = (uint64_t)on[i] * (on[i] - 1) / 2;
            for (uint32_t j = 0; j < i; ++j)
            {
                acc ^= s->orig[(base + on[j]) * s->owords + w];
            }
        }
        if (acc)
        {
            return false;
        }
    }
    return true;
}

/* 64 x 64 bit transpose, bit j of a[i] <-> bit i of a[j] */
static void transpose64(uint64_t a[64])
{
    uint64_t m = 0x00000000FFFFFFFFULL;
    for (uint32_t j = 32; j; j >>= 1, m ^= m << j)
    {
        for (uint32_t k = 0; k < 64; k = (k + j + 1) & ~j)
        {
            const uint64_t t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
        }
    }
}

/* the linear system is consistent: try its solutions on the original system */
static void try_solutions(Worker *w, const uint32_t rank)
{
    Search *const s = w->s;
    const uint32_t N = s->N, rw = s->rw;
    const uint32_t nullity = N - 1 - rank;
    if (nullity > MAX_NULLITY)
    {
        ++w->skipped;
        return;
    }

    uint32_t free_col[MAX_NULLITY];
    uint32_t f = 0;
    for (uint32_t b = 0; b + 1 < N && f < nullity; ++b)
    {
        if (!w->have[b])
        {
            free_col[f++] = b;
        }
    }

    for (uint32_t i = 0; i < s->v; ++i)
    {
        w->full[s->k + i] = (w->y >> i) & 1ULL;
    }

    for (uint64_t mask = 0; mask < (1ULL << nullity); ++mask)
    {
        uint64_t *const x = w->sol;
        memset(x, 0, rw * sizeof(uint64_t));
        x[(N - 1) / 64] |= 1ULL << ((N - 1) % 64); /* the constant monomial */
        for (uint32_t i = 0; i < nullity; ++i)
        {
            if ((mask >> i) & 1ULL)
            {
                x[free_col[i] / 64] |= 1ULL << (free_col[i] % 64);
            }
        }
        /* back substitution: a pivot row only has bits above its pivot */
        for (int64_t b = (int64_t)N - 2; b >= 0; --b)
        {
            if (!w->have[b])
            {
                continue;
            }
            const uint64_t *const p = w->piv + (uint64_t)b * rw;
            uint64_t acc = 0;
            for (uint32_t t = b / 64; t < rw; ++t)
            {
                acc ^= p[t] & x[t];
            }
            x[b / 64] |= (uint64_t)__builtin_parityll(acc) << (b % 64);
        }

        for (uint32_t i = 0; i < s->k; ++i)
        {
            const uint32_t c = s->col[1] + i;
            w->full[i] = (x[c / 64] >> (c % 64)) & 1ULL;
        }
        if (check_solution(s, w->full))
        {
            pthread_mutex_lock(&s->lock);
            if (!s->found)
            {
                memcpy(s->solution, w->full, s->var_num * sizeof(bool));
                __atomic_store_n(&s->found, 1, __ATOMIC_RELAXED);
            }
            pthread_mutex_unlock(&s->lock);
            return;
        }
    }
}

/* every y is fixed: solve by linearisation */
static void leaf(Worker *w, uint64_t *const *coef)
{
    Search *const s = w->s;
    const uint32_t N = s->N, rw = s->rw;
    ++w->leaves;

    const uint64_t *column[MAX_MONO];
    for (uint32_t j = 0; j <= s->d; ++j)
    {
        for (uint32_t q = 0; q < s->count[j]; ++q)
        {
            column[s->col[j] + q] = coef[j] + (uint64_t)q * s->words;
        }
    }

    memset(w->have, 0, N);
    uint32_t rank = 0;
    for (uint32_t we = 0; we < s->words; ++we)
    {
        /* transpose the next 64 equations from columns to rows */
        for (uint32_t cb = 0; cb < rw; ++cb)
        {
            uint64_t a[64];
            const uint32_t num = (N - 64 * cb < 64) ? N - 64 * cb : 64;
            for (uint32_t c = 0; c < num; ++c)
            {
                a[c] = column[64 * cb + c][we];
            }
            memset(a + num, 0, (64 - num) * sizeof(uint64_t));
            transpose64(a);
            for (uint32_t e = 0; e < 64; ++e)
            {
                w->rows[(uint64_t)e * rw + cb] = a[e];
            }
        }

        const uint32_t row_num = (s->E - 64 * we < 64) ? s->E - 64 * we : 64;
        for (uint32_t e = 0; e < row_num; ++e)
        {
            uint64_t *const row = w->rows + (uint64_t)e * rw;
            for (uint32_t t = 0; t < rw; ++t)
            {
                while (row[t])
                {
                    const uint32_t b = 64 * t + __builtin_ctzll(row[t]);
                    if (b == N - 1)
                    {
                        return; /* the equation 1 = 0: inconsistent */
                    }
                    uint64_t *const p = w->piv + (uint64_t)b * rw;
                    if (!w->have[b])
                    {
                        memcpy(p + t, row + t, (rw - t) * sizeof(uint64_t));
                        w->have[b] = 1;
                        ++rank;
                        goto next_row;
                    }
                    for (uint32_t u = t; u < rw; ++u)
                    {
                        row[u] ^= p[u];
                    }
                }
            }
        next_row:;
        }
    }

    try_solutions(w, rank);
}

/* ===========================================================================
 *                              enumeration
 * ===========================================================================
 */

/* the coefficients after y_{w-1} = 1, from those with w variables left */
static void fix_one(Worker *wk, uint64_t *const *src, const uint32_t w)
{
    const Search *const s = wk->s;
    for (uint32_t j = 0; j <= s->d; ++j)
    {
        const uint32_t t = s->tdeg[j];
        const uint64_t vec = (uint64_t)s->count[j] * s->words;
        const uint64_t low = s->size[w - 1][t];
        const uint64_t high = s->size[w - 1][t - 1];
        uint64_t *const dst = wk->scratch[w - 1][j];
        memcpy(dst, src[j], low * vec * sizeof(uint64_t));
        const uint32_t *const map = s->embed[w - 1][t];
        const uint64_t *from = src[j] + low * vec;
        for (uint64_t i = 0; i < high; ++i, from += vec)
        {
            uint64_t *const to = dst + (uint64_t)map[i] * vec;
            for (uint64_t u = 0; u < vec; ++u)
            {
                to[u] ^= from[u];
            }
        }
    }
}

static void walk(Worker *wk, uint64_t *const *coef, const uint32_t w)
{
    if (__atomic_load_n(&wk->s->found, __ATOMIC_RELAXED))
    {
        return;
    }
    if (0 == w)
    {
        leaf(wk, coef);
        return;
    }

    fix_one(wk, coef, w);
    wk->y |= 1ULL << (w - 1);
    walk(wk, wk->scratch[w - 1], w - 1);
    wk->y &= ~(1ULL << (w - 1));

    /* y_{w-1} = 0 keeps exactly the leading part of every group */
    walk(wk, coef, w - 1);
}

static void *work(void *arg)
{
    Worker *const wk = (Worker *)arg;
    Search *const s = wk->s;

    while (!__atomic_load_n(&s->found, __ATOMIC_RELAXED))
    {
        const uint64_t task = __atomic_fetch_add(&s->next_task, 1, __ATOMIC_RELAXED);
        if (task >= s->task_num)
        {
            break;
        }

        uint64_t *coef[MAX_DEG];
        memcpy(coef, s->root, sizeof(coef));
        wk->y = 0;
        uint32_t w = s->v;
        for (uint32_t i = 0; i < s->split; ++i, --w)
        {
            if ((task >> i) & 1ULL)
            {
                fix_one(wk, coef, w);
                memcpy(coef, wk->scratch[w - 1], sizeof(coef));
                wk->y |= 1ULL << (w - 1);
            }
        }
        walk(wk, coef, w);

        pthread_mutex_lock(&s->lock);
        ++s->done_task;
        s->leaves += wk->leaves;
        s->skipped += wk->skipped;
        wk->leaves = 0;
        wk->skipped = 0;
        const double now = wall();
        if (s->verbose && !s->found && now - s->report > 30.0)
        {
            s->report = now;
            PRINTF_STAMP("\t\t%" PRIu64 " of %" PRIu64 " blocks searched, at most %.0f s left\n",
                         s->done_task, s->task_num,
                         (now - s->start) / s->done_task * (s->task_num - s->done_task));
        }
        pthread_mutex_unlock(&s->lock);
    }
    return NULL;
}

static void worker_init(Worker *wk, Search *s)
{
    memset(wk, 0, sizeof(*wk));
    wk->s = s;
    for (uint32_t w = 0; w < s->v; ++w)
    {
        for (uint32_t j = 0; j <= s->d; ++j)
        {
            wk->scratch[w][j] = SMALLOC(uint64_t, s->size[w][s->tdeg[j]] * s->count[j] * s->words);
        }
    }
    wk->rows = SMALLOC(uint64_t, 64ULL * s->rw);
    wk->piv = SMALLOC(uint64_t, (uint64_t)s->N * s->rw);
    wk->have = SMALLOC(uint8_t, s->N);
    wk->sol = SMALLOC(uint64_t, s->rw);
    wk->full = SMALLOC(bool, s->var_num);
}

static void worker_clear(Worker *wk)
{
    const Search *const s = wk->s;
    for (uint32_t w = 0; w < s->v; ++w)
    {
        for (uint32_t j = 0; j <= s->d; ++j)
        {
            free(wk->scratch[w][j]);
        }
    }
    free(wk->rows);
    free(wk->piv);
    free(wk->have);
    free(wk->sol);
    free(wk->full);
}

static Worker *worker_new(Search *s, const uint32_t num)
{
    Worker *const wk = SMALLOC(Worker, num);
    for (uint32_t i = 0; i < num; ++i)
    {
        worker_init(wk + i, s);
        wk[i].id = i;
    }
    return wk;
}

static void worker_delete(Worker *wk, const uint32_t num)
{
    if (wk)
    {
        for (uint32_t i = 0; i < num; ++i)
        {
            worker_clear(wk + i);
        }
        free(wk);
    }
}

DSearch *dsearch_open(const bool *sys, uint64_t eq_num, uint64_t var_num,
                      uint64_t term_num, const PolySet *ps,
                      const uint64_t *l_indices, uint64_t deg, uint64_t kvar_num,
                      uint64_t sub_deg, bool verbose)
{
    assert(deg >= 3 && deg <= MAX_DEG);
    assert(2 <= sub_deg && sub_deg < deg);
    assert(kvar_num < var_num && var_num - kvar_num < MAX_V && var_num <= 256);

    Search *const s = (Search *)calloc(1, sizeof(Search));
    if (NULL == s)
    {
        EXIT_WITH_MSG("[!] insufficient memory\n");
    }
    s->v = var_num - kvar_num;
    s->k = kvar_num;
    s->d = sub_deg;
    s->D = deg;
    s->eq_num = eq_num;
    s->var_num = var_num;
    s->term_num = term_num;
    s->mults = 0;
    for (uint32_t j = 0; j + 2 <= sub_deg; ++j)
    {
        s->mults += binom(kvar_num, j);
    }
    s->E = ps->num + eq_num * s->mults;
    s->words = (s->E + 63) / 64;
    s->verbose = verbose;
    for (uint32_t j = 0; j <= s->d; ++j)
    {
        s->tdeg[j] = s->D - j;
        s->count[j] = binom(s->k, j);
        s->N += s->count[j];
    }
    if (s->N > MAX_MONO)
    {
        EXIT_WITH_MSG("[!] more than %d kept monomials\n", MAX_MONO);
    }
    for (int64_t j = s->d, c = 0; j >= 0; --j)
    {
        s->col[j] = c;
        c += s->count[j];
    }
    s->rw = (s->N + 63) / 64;
    s->owords = (eq_num + 63) / 64;
    s->orig = (uint64_t *)calloc(term_num * s->owords, sizeof(uint64_t));
    if (NULL == s->orig)
    {
        EXIT_WITH_MSG("[!] insufficient memory\n");
    }

    if (verbose)
    {
        PRINTF_STAMP("\t\t%" PRIu32 " equations (%" PRIu64 " new, %" PRIu64
                     " original, %" PRIu64 " multiples of these) in %" PRIu32
                     " monomials, 2^%" PRIu32 " assignments\n",
                     s->E, ps->num, eq_num, eq_num * (s->mults - 1), s->N, s->v);
    }

    build_layout(s);
    build_root(s, sys, ps, l_indices);
    combine_equations(s);
    if (verbose)
    {
        uint64_t num = 0;
        for (uint32_t j = 0; j <= s->d; ++j)
        {
            num += s->size[s->v][s->tdeg[j]] * s->count[j];
        }
        PRINTF_STAMP("\t\tcoefficients of the specialised system: %.1f MB, about"
                     " twice that per thread\n",
                     num * s->words * sizeof(uint64_t) / 1048576.0);
    }
    pthread_mutex_init(&s->lock, NULL);
    return s;
}

void dsearch_close(DSearch *s)
{
    if (NULL == s)
    {
        return;
    }
    worker_delete(s->check, 1);
    worker_delete(s->prefix, 1);
    worker_delete(s->gen, s->gen_num);
    for (uint32_t w = 0; w <= s->v; ++w)
    {
        for (uint32_t t = 0; t <= s->D; ++t)
        {
            free(s->embed[w][t]);
        }
    }
    for (uint32_t j = 0; j <= s->d; ++j)
    {
        free(s->root[j]);
    }
    pthread_mutex_destroy(&s->lock);
    free(s->orig);
    free(s);
}

static void report_skipped(const uint64_t skipped)
{
    if (skipped)
    {
        PRINTF_ERR_STAMP("[!] %" PRIu64 " consistent systems had more than %d free"
                         " variables and were skipped; more polynomials are needed\n",
                         skipped, MAX_NULLITY);
    }
}

bool dsearch_cpu(DSearch *s, uint64_t thread_num, bool *solution)
{
    const uint32_t threads = thread_num ? thread_num : 1;
    s->solution = solution;
    s->found = 0;
    s->next_task = s->done_task = s->leaves = s->skipped = 0;
    /* enough blocks to balance the threads and to report progress */
    s->split = (s->v > 10) ? ((s->v - 10 < 10) ? s->v - 10 : 10) : 0;
    s->task_num = 1ULL << s->split;
    s->start = s->report = wall();

    Worker *const wk = worker_new(s, threads);
    pthread_t *const th = SMALLOC(pthread_t, threads);
    for (uint32_t i = 1; i < threads; ++i)
    {
        if (pthread_create(th + i, NULL, work, wk + i))
        {
            EXIT_WITH_MSG("[!] failed to create a search thread\n");
        }
    }
    work(wk);
    for (uint32_t i = 1; i < threads; ++i)
    {
        pthread_join(th[i], NULL);
    }

    const double secs = wall() - s->start;
    if (s->verbose)
    {
        PRINTF_STAMP("\t\tfinished %" PRIu64 " of %" PRIu64 " blocks, %" PRIu64
                     " assignments, in %.2f s\n",
                     s->done_task, s->task_num, s->leaves, secs);
    }
    report_skipped(s->skipped);

    worker_delete(wk, threads);
    free(th);
    return s->found;
}

/* ===========================================================================
 *                         data for the GPU search
 * ===========================================================================
 */

void dsearch_layout(const DSearch *s, uint32_t tf, DsLayout *L)
{
    assert(tf <= s->v);
    memset(L, 0, sizeof(*L));
    L->N = s->N;
    L->W = (s->E + 31) / 32;
    L->D = s->D;
    L->v = s->v;
    L->tf = tf;
    uint64_t words = 0;
    for (uint32_t o = 0; o <= s->D; ++o)
    {
        /* g_a has degree <= D - |a| in y */
        for (uint32_t j = 0; j <= s->d && j + o <= s->D; ++j)
        {
            L->cnt[o] += s->count[j];
        }
        if (o < s->D)
        {
            L->off[o] = words;
            words += binom(tf, o) * L->cnt[o] * L->W;
        }
    }
    L->block_words = words;
    L->top_words = binom(tf, s->D) * L->cnt[s->D] * L->W;
    if (words >> 32)
    {
        L->block_words = UINT64_MAX; /* far too large, offsets do not fit */
    }
}

/* the tables of one thread block, from the coefficients over y_0 .. y_{tf-1} */
static void write_tables(const Search *s, const DsLayout *L,
                         uint64_t *const *coef, uint64_t *acc, uint32_t *out)
{
    const uint32_t tf = L->tf;
    for (uint32_t o = 0; o < s->D && o <= tf; ++o)
    {
        const uint32_t cnt = L->cnt[o];
        const uint32_t first = s->N - cnt;
        uint32_t *entry = out + L->off[o];
        uint32_t I[MAX_DEG] = {0, 1, 2, 3, 4};
        do
        {
            /* the derivative is first used at this point of the Gray code */
            uint32_t mask = 0, point = 0;
            for (uint32_t t = 0; t < o; ++t)
            {
                mask |= 1U << I[t];
                if ((0 == t && I[0]) || (t && I[t - 1] + 1 != I[t]))
                {
                    point ^= 1U << (I[t] - 1);
                }
            }
            const uint32_t supp = point & ~mask;

            for (uint32_t j = 0; j <= s->d && j + o <= s->D; ++j)
            {
                const uint64_t vec = (uint64_t)s->count[j] * s->words;
                memset(acc, 0, vec * sizeof(uint64_t));

                /* sum of the coefficients of y^(I + T) for T in supp */
                uint32_t sub = supp;
                for (;;)
                {
                    if (o + __builtin_popcount(sub) <= s->tdeg[j])
                    {
                        uint32_t vars[32];
                        uint32_t len = 0;
                        for (uint32_t m = mask | sub; m; m &= m - 1)
                        {
                            vars[len++] = __builtin_ctz(m);
                        }
                        const uint64_t pos = ypos(s, tf, s->tdeg[j], vars, len);
                        const uint64_t *const src = coef[j] + pos * vec;
                        for (uint64_t u = 0; u < vec; ++u)
                        {
                            acc[u] ^= src[u];
                        }
                    }
                    if (!sub)
                    {
                        break;
                    }
                    sub = (sub - 1) & supp;
                }

                for (uint32_t w = 0; w < L->W; ++w)
                {
                    uint32_t *const dst = entry + (uint64_t)w * cnt + (s->col[j] - first);
                    for (uint32_t q = 0; q < s->count[j]; ++q)
                    {
                        dst[q] = (uint32_t)(acc[(uint64_t)q * s->words + w / 2] >> (32 * (w & 1)));
                    }
                }
            }
            entry += (uint64_t)cnt * L->W;
        } while (o && next_subset(I, o, tf));
    }
}

/* the D-th order derivatives are the coefficients of the monomials of degree D
 * in y, which only the constant column has */
static void write_top(const Search *s, const DsLayout *L, uint64_t *const *coef,
                      uint32_t *top)
{
    if (L->tf < s->D)
    {
        return;
    }
    uint32_t I[MAX_DEG] = {0, 1, 2, 3, 4};
    uint64_t e = 0;
    do
    {
        const uint64_t pos = ypos(s, L->tf, s->D, I, s->D);
        const uint64_t *const src = coef[0] + pos * s->words;
        for (uint32_t w = 0; w < L->W; ++w)
        {
            top[e * L->W + w] = (uint32_t)(src[w / 2] >> (32 * (w & 1)));
        }
        ++e;
    } while (next_subset(I, s->D, L->tf));
}

typedef struct
{
    Worker *wk;
    const DsLayout *L;
    uint64_t **coef; /* after the variables of the host loop are fixed */
    uint32_t kf, split;
    uint64_t *next_task;
    uint32_t *blocks;
    uint64_t *acc;
} GenJob;

static void gen_walk(GenJob *job, uint64_t *const *coef, const uint32_t w,
                     const uint64_t block)
{
    Worker *const wk = job->wk;
    const uint32_t tf = job->L->tf;
    if (w == tf)
    {
        write_tables(wk->s, job->L, coef, job->acc,
                     job->blocks + block * job->L->block_words);
        return;
    }
    gen_walk(job, coef, w - 1, block);
    fix_one(wk, coef, w);
    gen_walk(job, wk->scratch[w - 1], w - 1, block | (1ULL << (w - 1 - tf)));
}

static void *gen_work(void *arg)
{
    GenJob *const job = (GenJob *)arg;
    Worker *const wk = job->wk;
    const uint32_t tf = job->L->tf;
    for (;;)
    {
        const uint64_t task = __atomic_fetch_add(job->next_task, 1, __ATOMIC_RELAXED);
        if (task >= (1ULL << job->split))
        {
            break;
        }

        uint64_t *coef[MAX_DEG];
        memcpy(coef, job->coef, sizeof(coef));
        uint32_t w = tf + job->kf;
        uint64_t block = 0;
        for (uint32_t i = 0; i < job->split; ++i, --w)
        {
            if ((task >> i) & 1ULL)
            {
                fix_one(wk, coef, w);
                memcpy(coef, wk->scratch[w - 1], sizeof(coef));
                block |= 1ULL << (w - 1 - tf);
            }
        }
        gen_walk(job, coef, w, block);
    }
    return NULL;
}

void dsearch_tables(DSearch *s, const DsLayout *L, uint32_t kf, uint64_t sfval,
                    uint64_t thread_num, uint32_t *blocks, uint32_t *top)
{
    const uint32_t tf = L->tf;
    assert(tf + kf <= s->v);
    const uint32_t sf = s->v - tf - kf;
    if (NULL == s->prefix)
    {
        s->prefix = worker_new(s, 1);
        s->prefix_ok = 0;
        s->prefix_num = sf;
    }
    if (s->prefix_num != sf)
    {
        s->prefix_num = sf;
        s->prefix_ok = 0;
    }

    /* fix y_{v-1} first, so that counting through sfval reuses most levels */
    if (0 == s->prefix_ok)
    {
        memcpy(s->level[0], s->root, sizeof(s->root));
    }
    else
    {
        const uint64_t diff = sfval ^ s->prefix_val;
        const uint32_t same = diff ? sf - (64 - __builtin_clzll(diff)) : sf;
        if (same < s->prefix_ok)
        {
            s->prefix_ok = same;
        }
    }
    for (uint32_t i = s->prefix_ok; i < sf; ++i)
    {
        const uint32_t w = s->v - i;
        if ((sfval >> (sf - 1 - i)) & 1ULL)
        {
            fix_one(s->prefix, s->level[i], w);
            memcpy(s->level[i + 1], s->prefix->scratch[w - 1], sizeof(s->level[0]));
        }
        else
        {
            memcpy(s->level[i + 1], s->level[i], sizeof(s->level[0]));
        }
    }
    s->prefix_ok = sf;
    s->prefix_val = sfval;

    const uint32_t threads = thread_num ? thread_num : 1;
    if (NULL == s->gen)
    {
        s->gen = worker_new(s, threads);
        s->gen_num = threads;
    }
    assert(threads <= s->gen_num);

    if (top)
    { /* the same for every block, so take the block with all zeros */
        write_top(s, L, s->level[sf], top);
    }

    uint32_t split = 0;
    while (split < kf && (1U << split) < 4 * threads)
    {
        ++split;
    }
    uint64_t next_task = 0;
    GenJob *const job = SMALLOC(GenJob, threads);
    pthread_t *const th = SMALLOC(pthread_t, threads);
    for (uint32_t i = 0; i < threads; ++i)
    {
        job[i].wk = s->gen + i;
        job[i].L = L;
        job[i].coef = s->level[sf];
        job[i].kf = kf;
        job[i].split = split;
        job[i].next_task = &next_task;
        job[i].blocks = blocks;
        job[i].acc = SMALLOC(uint64_t, (uint64_t)s->N * s->words);
    }
    for (uint32_t i = 1; i < threads; ++i)
    {
        if (pthread_create(th + i, NULL, gen_work, job + i))
        {
            EXIT_WITH_MSG("[!] failed to create a search thread\n");
        }
    }
    gen_work(job);
    for (uint32_t i = 1; i < threads; ++i)
    {
        pthread_join(th[i], NULL);
    }
    for (uint32_t i = 0; i < threads; ++i)
    {
        free(job[i].acc);
    }
    free(job);
    free(th);
}

bool dsearch_check(DSearch *s, uint64_t y, bool *solution)
{
    if (NULL == s->check)
    {
        s->check = worker_new(s, 1);
    }
    Worker *const wk = s->check;
    s->solution = solution;
    s->found = 0;
    wk->y = y;

    uint64_t *coef[MAX_DEG];
    memcpy(coef, s->root, sizeof(coef));
    for (uint32_t w = s->v; w; --w)
    {
        if ((y >> (w - 1)) & 1ULL)
        {
            fix_one(wk, coef, w);
            memcpy(coef, wk->scratch[w - 1], sizeof(coef));
        }
    }
    leaf(wk, coef);
    return s->found;
}

uint64_t dsearch_skipped(const DSearch *s)
{
    return s->check ? s->check->skipped : 0;
}
