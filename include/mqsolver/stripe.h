/* stripe.h: selection of the Macaulay matrix rows, one stripe (D', d') at a
 *      time, following "Improved preprocessing for the Crossbred algorithm and
 *      application to the MQ problem" (Lemma 1, Algorithm 2, Algorithm 3),
 *      for D = 3, 4 or 5 and 1 <= d < D.
 */

#ifndef __STRIPE_H__
#define __STRIPE_H__

#include <stdbool.h>
#include <stdint.h>

#include "util.h"

/* stripes of D = 5: (2,1) (3,1) (3,2) (4,1..3) (5,1..4) */
#define STRIPE_MAX 10

typedef struct
{
    uint32_t D;       /* degree of the rows */
    uint32_t d;       /* 1 + degree of their multipliers in the kept variables */
    uint64_t cols;    /* columns with degree D and exactly d+1 kept variables */
    uint64_t cands;   /* children of selected parents which pass the criterion */
    uint64_t removed; /* children rejected by the criterion */
    uint64_t taken;   /* rows put into the matrix */
} StripeStat;

typedef struct
{
    uint64_t *ids;  /* row ids of the Macaulay matrix, ascending */
    uint64_t count; /* number of ids */
    uint64_t topup; /* rows added after the last stripe (included in count) */
    uint64_t r;     /* surplus of rows over columns that was aimed for */
    uint32_t stripe_num;
    StripeStat stripes[STRIPE_MAX];
} RowSel;

/* function: stripe_select
 * usage: choose the rows of the degree D Macaulay matrix
 * arguments:
 *      1) sys: the MQ system, eq_num rows of term_num bools without squares
 *              (degree 2 terms first, in colex order)
 *      2) eq_num, 3) var_num, 4) term_num: dimensions of sys
 *      5) deg: degree D of the Macaulay matrix, 3, 4 or 5
 *      6) kvar_num: number of variables to keep (indices 0 .. k-1)
 *         sub_deg: degree d of the sub-system in the kept variables; only
 *              rows whose multiplier has at least d - 1 kept variables are
 *              returned
 *      8) literal: sample with the row limits exactly as printed in
 *              Algorithm 2; otherwise a stripe which has too few candidates
 *              passes its shortfall on to later stripes
 *      9) surplus: rows wanted beyond the number of non-linear columns,
 *              0 picks the default
 *      10) keq_num: number of sub-system candidates, used by the default
 * return: the selection, free it with stripe_free
 */
RowSel *stripe_select(const bool *sys, uint64_t eq_num, uint64_t var_num,
                      uint64_t term_num, uint64_t deg, uint64_t kvar_num,
                      uint64_t sub_deg, bool literal, uint64_t surplus,
                      uint64_t keq_num);

/* function: stripe_all_rows
 * usage: ids (ascending) of all rows u * f_i whose multiplier u has at least
 *      sub_deg - 1 kept variables, i.e. the matrix without the criterion
 * return: array of *count ids, release it with free
 */
uint64_t *stripe_all_rows(uint64_t eq_num, uint64_t var_num, uint64_t deg,
                          uint64_t kvar_num, uint64_t sub_deg, uint64_t *count);

/* function: stripe_print
 * usage: print the per-stripe counts
 */
void stripe_print(const RowSel *sel);

/* function: stripe_free
 * usage: release a selection
 */
void stripe_free(RowSel *sel);

#endif /* __STRIPE_H__ */
