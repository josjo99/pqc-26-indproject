/* stripe.c: implementation of stripe.h
 */

#include "stripe.h"
#include "macaulay.h" /* mono_idx */
#include "mq_math.h"

#define NOT_A_PIVOT UINT32_MAX

/* a row (u, i) of the Macaulay matrix: u * f_i with deg u <= 3 */
typedef struct
{
    uint16_t eq;
    uint8_t v[3]; /* variables of u, ascending; the stripe knows how many */
} Tag;

typedef struct
{
    Tag *tags;
    uint64_t num;
} TagList;

/* ===========================================================================
 *      the criterion: pivot columns of Mac_{e, i}(F^top) for e = 2, 3
 * ===========================================================================
 */

/* incremental row echelon form over GF(2); the pivot of a row is its set bit
 * with the lowest colex rank, an order compatible with multiplication */
typedef struct
{
    uint64_t col_num;
    uint64_t word_num;
    uint64_t **basis; /* basis[c]: row whose pivot is column c, or NULL */
    uint32_t *level;  /* level[c]: first equation giving a pivot on column c */
} Echelon;

static void ech_init(Echelon *ech, const uint64_t col_num)
{
    ech->col_num = col_num;
    ech->word_num = (col_num + 63) / 64;
    ech->basis = (uint64_t **)calloc(col_num ? col_num : 1, sizeof(uint64_t *));
    ech->level = SMALLOC(uint32_t, col_num ? col_num : 1);
    if (NULL == ech->basis)
    {
        EXIT_WITH_MSG("[!] insufficient memory\n");
    }
    memset(ech->level, 0xFF, (col_num ? col_num : 1) * sizeof(uint32_t));
}

/* reduce row (modified in place) and keep it if it gives a new pivot */
static void ech_add(Echelon *ech, uint64_t *row, const uint32_t eq)
{
    for (uint64_t w = 0; w < ech->word_num; ++w)
    {
        while (row[w])
        {
            const uint64_t col = 64 * w + __builtin_ctzll(row[w]);
            const uint64_t *const b = ech->basis[col];
            if (NULL == b)
            {
                ech->basis[col] = SMALLOC(uint64_t, ech->word_num);
                memcpy(ech->basis[col], row, ech->word_num * sizeof(uint64_t));
                ech->level[col] = eq;
                return;
            }
            for (uint64_t t = w; t < ech->word_num; ++t)
            {
                row[t] ^= b[t];
            }
        }
    }
}

/* keep the pivot levels, release the rows */
static void ech_drop_rows(Echelon *ech)
{
    for (uint64_t c = 0; c < ech->col_num; ++c)
    {
        free(ech->basis[c]);
    }
    free(ech->basis);
    ech->basis = NULL;
}

static inline uint64_t rank2(const uint64_t a, const uint64_t b)
{
    return b * (b - 1) / 2 + a;
}

static inline uint64_t rank3(const uint64_t a, const uint64_t b,
                             const uint64_t c)
{
    return c * (c - 1) * (c - 2) / 6 + rank2(a, b);
}

/* Mac_{2,i}(F^top) is spanned by the degree 2 parts of f_0 .. f_i */
static void crit_deg2(Echelon *ech, const bool *sys, const uint64_t eq_num,
                      const uint64_t var_num, const uint64_t term_num)
{
    ech_init(ech, var_num * (var_num - 1) / 2);
    uint64_t *row = SMALLOC(uint64_t, ech->word_num);
    for (uint64_t i = 0; i < eq_num; ++i)
    {
        memset(row, 0, ech->word_num * sizeof(uint64_t));
        for (uint64_t t = 0; t < ech->col_num; ++t)
        {
            if (sys[i * term_num + t])
            {
                row[t / 64] |= 1ULL << (t % 64);
            }
        }
        ech_add(ech, row, i);
    }
    free(row);
    ech_drop_rows(ech);
}

/* Mac_{3,i}(F^top) is spanned by x_v * f_j^top, j <= i; in the top degree part
 * every term which already contains x_v vanishes */
static void crit_deg3(Echelon *ech, const bool *sys, const uint64_t eq_num,
                      const uint64_t var_num, const uint64_t term_num)
{
    const uint64_t quad_num = var_num * (var_num - 1) / 2;
    ech_init(ech, var_num * (var_num - 1) * (var_num - 2) / 6);
    uint64_t *row = SMALLOC(uint64_t, ech->word_num);
    uint8_t *ta = SMALLOC(uint8_t, quad_num), *tb = SMALLOC(uint8_t, quad_num);

    for (uint64_t i = 0; i < eq_num; ++i)
    {
        uint64_t cnt = 0, t = 0;
        for (uint64_t b = 1; b < var_num; ++b)
        {
            for (uint64_t a = 0; a < b; ++a, ++t)
            {
                if (sys[i * term_num + t])
                {
                    ta[cnt] = a;
                    tb[cnt++] = b;
                }
            }
        }

        for (uint64_t v = 0; v < var_num; ++v)
        {
            memset(row, 0, ech->word_num * sizeof(uint64_t));
            for (uint64_t j = 0; j < cnt; ++j)
            {
                const uint64_t a = ta[j], b = tb[j];
                if (a == v || b == v)
                {
                    continue;
                }
                const uint64_t col = (v < a) ? rank3(v, a, b)
                                             : ((v < b) ? rank3(a, v, b)
                                                        : rank3(a, b, v));
                row[col / 64] |= 1ULL << (col % 64);
            }
            ech_add(ech, row, i);
        }
    }

    free(row);
    free(ta);
    free(tb);
    ech_drop_rows(ech);
}

/* true if row (u, i) is removed: Mac_{|u|, i}(F^top) has a pivot on u */
static inline bool rejected(const Echelon *crit, const Tag *tag,
                            const uint32_t len)
{
    if (2 == len)
    {
        return crit[2].level[rank2(tag->v[0], tag->v[1])] <= tag->eq;
    }
    if (3 == len)
    {
        return crit[3].level[rank3(tag->v[0], tag->v[1], tag->v[2])] <= tag->eq;
    }
    return false;
}

/* ===========================================================================
 *                              stripe generation
 * ===========================================================================
 */

/* all rows of stripe (D, d) which Lemma 1 derives from the selected parent rows
 * and which pass the criterion */
static TagList candidates(const TagList *parents, const uint32_t D,
                          const uint32_t d, const uint32_t var_num,
                          const uint32_t kvar_num, const Echelon *crit,
                          uint64_t *removed)
{
    const uint32_t plen = D - 3;           /* deg of the parent multiplier */
    const bool kept_lambda = (d == D - 1); /* case (b) of Lemma 1 */
    const uint32_t limit = kept_lambda ? kvar_num : var_num;

    TagList out = {NULL, 0};
    out.tags = SMALLOC(Tag, parents->num * limit + 1);
    *removed = 0;

    for (uint64_t p = 0; p < parents->num; ++p)
    {
        const Tag *const par = parents->tags + p;
        uint32_t lo = plen ? par->v[plen - 1] + 1U : 0U;
        if (!kept_lambda && lo < kvar_num)
        {
            lo = kvar_num;
        }

        for (uint32_t lambda = lo; lambda < limit; ++lambda)
        {
            Tag child = *par;
            child.v[plen] = lambda;
            if (rejected(crit, &child, plen + 1))
            {
                ++(*removed);
                continue;
            }
            out.tags[out.num++] = child;
        }
    }

    return out;
}

/* move a random sample of size take of list[from ..] to list[from .. from+take) */
static void sample(TagList *list, const uint64_t from, const uint64_t take)
{
    for (uint64_t j = from; j < from + take; ++j)
    {
        const uint64_t r = j + (uint64_t)rand() % (list->num - j);
        const Tag tmp = list->tags[j];
        list->tags[j] = list->tags[r];
        list->tags[r] = tmp;
    }
}

static uint64_t row_id(const Tag *tag, const uint32_t len, const uint64_t deg,
                       const uint64_t eq_num, const uint64_t var_num)
{
    uint64_t vars[3];
    for (uint32_t j = 0; j < len; ++j)
    {
        vars[j] = tag->v[j];
    }
    return eq_num * mono_idx(deg - 2, var_num, vars, len) + tag->eq;
}

static int cmp_u64(const void *a, const void *b)
{
    const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

RowSel *stripe_select(const bool *sys, uint64_t eq_num, uint64_t var_num,
                      uint64_t term_num, uint64_t deg, uint64_t kvar_num,
                      uint64_t sub_deg, bool literal, uint64_t surplus,
                      uint64_t keq_num)
{
    assert(3 <= deg && deg <= 5);
    assert(var_num <= UINT8_MAX && eq_num <= UINT16_MAX);
    assert(kvar_num < var_num);
    assert(1 <= sub_deg && sub_deg < deg);

    RowSel *sel = SMALLOC(RowSel, 1);
    memset(sel, 0, sizeof(RowSel));

    /* Corollary 1: r = N + n - k - 1, N = monomials of degree <= d in the
     * kept variables */
    const uint64_t r_paper = sum_binom(kvar_num, sub_deg) + var_num - kvar_num - 1;
    if (surplus)
    {
        sel->r = surplus;
    }
    else if (literal)
    {
        sel->r = r_paper;
    }
    else
    {
        sel->r = ((r_paper > keq_num) ? r_paper : keq_num) + 64;
    }

    Echelon crit[4];
    memset(crit, 0, sizeof(crit));
    if (deg >= 4)
    {
        crit_deg2(crit + 2, sys, eq_num, var_num, term_num);
    }
    if (deg >= 5)
    {
        crit_deg3(crit + 3, sys, eq_num, var_num, term_num);
    }

    TagList chosen[6][5]; /* chosen[D][d]: selected rows of stripe (D, d) */
    TagList last[5];      /* all candidates of the degree deg stripes */
    memset(chosen, 0, sizeof(chosen));
    memset(last, 0, sizeof(last));

    int64_t balance = 0; /* rows minus columns of all stripes so far */
    uint64_t T = 0;      /* Algorithm 2: accumulated corank */
    uint64_t nl_num = 0;

    for (uint32_t D = 2; D <= deg; ++D)
    {
        uint64_t deficit = 0; /* rows still owed within this degree */
        for (uint32_t d = 1; d < D; ++d)
        {
            /* stripes below sub_deg are not part of the matrix. Their rows
             * are only generated because later stripes grow out of them */
            const bool parent_only = (d < sub_deg);
            StripeStat *const st = sel->stripes + sel->stripe_num++;
            st->D = D;
            st->d = d;
            st->cols = parent_only ? 0 : binom(kvar_num, d + 1) * binom(var_num - kvar_num, D - d - 1);
            nl_num += st->cols;

            TagList cand;
            if (2 == D)
            { /* base case: the original equations */
                cand.tags = SMALLOC(Tag, eq_num);
                cand.num = eq_num;
                memset(cand.tags, 0, eq_num * sizeof(Tag));
                for (uint64_t i = 0; i < eq_num; ++i)
                {
                    cand.tags[i].eq = i;
                }
            }
            else
            {
                const TagList *const parents =
                    (d == D - 1) ? &chosen[D - 1][D - 2] : &chosen[D - 1][d];
                cand = candidates(parents, D, d, var_num, kvar_num, crit,
                                  &st->removed);
            }
            st->cands = cand.num;

            uint64_t take = cand.num;
            if (parent_only)
            { /* keep every candidate as a possible parent */
            }
            else if (D > 2 && d < D - 1)
            { /* case (a): n_rows = n_columns */
                const uint64_t want = literal ? st->cols + 1 : st->cols + deficit;
                take = MIN(cand.num, want);
            }
            else if (D > 2)
            { /* case (b): add the surplus r */
                uint64_t want;
                if (literal)
                {
                    want = (T <= sel->r + st->cols) ? sel->r + st->cols - T + 1 : 0;
                }
                else
                {
                    const int64_t gap = (int64_t)(sel->r + st->cols) - balance;
                    want = st->cols + deficit;
                    if (gap > (int64_t)want)
                    {
                        want = gap;
                    }
                }
                take = MIN(cand.num, want);
            }

            if (!parent_only)
            {
                sample(&cand, 0, take);
                st->taken = take;
                deficit = (deficit + st->cols > take) ? deficit + st->cols - take : 0;
                balance += (int64_t)take - (int64_t)st->cols;
                if (d == D - 1 && take > st->cols)
                { /* corank is at least rows - columns */
                    T += take - st->cols;
                }
            }
            else
            {
                st->taken = 0;
            }

            chosen[D][d].tags = SMALLOC(Tag, take + 1);
            chosen[D][d].num = take;
            memcpy(chosen[D][d].tags, cand.tags, take * sizeof(Tag));

            if (D == deg)
            {
                last[d] = cand;
            }
            else
            {
                free(cand.tags);
            }
        }
    }

    uint64_t total = 0;
    for (uint32_t s = 0; s < sel->stripe_num; ++s)
    {
        total += sel->stripes[s].taken;
    }

    /* not enough rows overall: use degree D candidates which were not taken */
    uint64_t extra[5] = {0};
    if (!literal)
    {
        for (uint32_t d = deg - 1; d >= sub_deg && total < nl_num + sel->r; --d)
        {
            const uint64_t taken = chosen[deg][d].num;
            const uint64_t add = MIN(last[d].num - taken, nl_num + sel->r - total);
            sample(last + d, taken, add);
            extra[d] = add;
            total += add;
            sel->topup += add;
        }
    }

    sel->ids = SMALLOC(uint64_t, total + 1);
    for (uint32_t D = 2; D <= deg; ++D)
    {
        for (uint32_t d = sub_deg; d < D; ++d)
        {
            const TagList *const list = (D == deg) ? last + d : chosen[D] + d;
            const uint64_t num = chosen[D][d].num + ((D == deg) ? extra[d] : 0);
            for (uint64_t j = 0; j < num; ++j)
            {
                sel->ids[sel->count++] =
                    row_id(list->tags + j, D - 2, deg, eq_num, var_num);
            }
        }
    }
    assert(sel->count == total);
    qsort(sel->ids, sel->count, sizeof(uint64_t), cmp_u64);

    for (uint32_t D = 2; D <= deg; ++D)
    {
        for (uint32_t d = 1; d < D; ++d)
        {
            free(chosen[D][d].tags);
        }
    }
    for (uint32_t d = 1; d < deg; ++d)
    {
        free(last[d].tags);
    }
    if (deg >= 4)
    {
        free(crit[2].level);
    }
    if (deg >= 5)
    {
        free(crit[3].level);
    }

    return sel;
}

void stripe_print(const RowSel *sel)
{
    uint64_t cols = 0, removed = 0;
    PRINTF_STAMP("\t\tstripe       columns    candidates       removed         rows\n");
    for (uint32_t s = 0; s < sel->stripe_num; ++s)
    {
        const StripeStat *const st = sel->stripes + s;
        PRINTF_STAMP("\t\t(%" PRIu32 ",%" PRIu32 ")  %12" PRIu64 "  %12" PRIu64
                     "  %12" PRIu64 " %12" PRIu64 "\n",
                     st->D, st->d, st->cols, st->cands, st->removed, st->taken);
        cols += st->cols;
        removed += st->removed;
    }
    PRINTF_STAMP("\t\trows: %" PRIu64 " (%" PRIu64 " added at the end), non-linear"
                 " columns: %" PRIu64 ", removed by the criterion: %" PRIu64 "\n",
                 sel->count, sel->topup, cols, removed);
}

void stripe_free(RowSel *sel)
{
    if (sel)
    {
        free(sel->ids);
        free(sel);
    }
}
