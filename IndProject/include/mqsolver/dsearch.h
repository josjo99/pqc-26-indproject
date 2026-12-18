/* dsearch.h: the second step of Crossbred for sub-system degree d >= 2. For
 *      every assignment of the variables y = x_k .. x_{n-1} the original
 *      equations and the polynomials from preprocessing become equations of
 *      degree <= d in x_0 .. x_{k-1}, which are solved by linearisation.
 *      This module holds the system and searches it on the CPU; the GPU search
 *      is in dsearch_gpu.h.
 */

#ifndef __DSEARCH_H__
#define __DSEARCH_H__

#include <stdbool.h>
#include <stdint.h>

#include "rmac.h"
#include "util.h"

/* linearly independent polynomials over the columns which are not non-linear;
 * column j is bit 63 - j % 64 of word j / 64, as in RMac */
typedef struct
{
    uint64_t lt_num; /* number of columns */
    uint64_t slots;  /* words per polynomial */
    uint64_t cap;    /* maximal number of polynomials */
    uint64_t num;    /* number of polynomials held */
    uint64_t *rows;  /* the polynomials */
    uint64_t *basis; /* the same space in echelon form */
    uint64_t *lead;  /* lead[i]: leading column of basis row i */
} PolySet;

PolySet *polyset_create(uint64_t cap, uint64_t lt_num);
void polyset_free(PolySet *ps);

/* function: polyset_add
 * usage: append the polynomial held in columns start .. start + lt_num - 1 of
 *      row ridx, unless the set is full or already spans it
 * return: true if it was appended
 */
bool polyset_add(PolySet *ps, RMac *sys, uint64_t ridx, uint64_t start);

#define DS_MAX_DEG 5

/* the system, ready to be searched */
typedef struct DSearch DSearch;

/* how the data of the GPU search is laid out. A linear system has N columns
 * (kept monomials, degree d first, the constant last) of W words with one bit
 * per equation. The table of order o holds, for every set of o of the tf
 * variables which a thread block enumerates, the o-th order derivative of the
 * system: only the last cnt[o] columns of it can be non-zero. Within a table
 * entry, word w of column c is at w * cnt[o] + c - (N - cnt[o]) */
typedef struct
{
    uint32_t N;  /* columns of a linear system */
    uint32_t W;  /* 32-bit words per column */
    uint32_t D;  /* degree of the Macaulay matrix */
    uint32_t v;  /* number of variables to enumerate */
    uint32_t tf; /* variables which one thread block enumerates */
    uint32_t cnt[DS_MAX_DEG + 1];
    uint32_t off[DS_MAX_DEG]; /* first word of the table of order o < D */
    uint64_t block_words;     /* words of the tables of orders 0 .. D-1 */
    uint64_t top_words;       /* words of the table of order D, shared by all */
} DsLayout;

/* function: dsearch_open
 * usage: prepare a search
 * arguments:
 *      1) sys: the MQ system, eq_num rows of term_num bools without squares
 *      2) eq_num, 3) var_num, 4) term_num: dimensions of sys
 *      5) ps: polynomials from preprocessing
 *      6) l_indices: Macaulay column of each polynomial column
 *      7) deg: degree D of the Macaulay matrix
 *      8) kvar_num: number of variables kept (indices 0 .. k-1)
 *      9) sub_deg: degree d, 2 <= d < D
 *      10) verbose: print the dimensions
 * return: the search, to be released with dsearch_close
 */
DSearch *dsearch_open(const bool *sys, uint64_t eq_num, uint64_t var_num,
                      uint64_t term_num, const PolySet *ps,
                      const uint64_t *l_indices, uint64_t deg, uint64_t kvar_num,
                      uint64_t sub_deg, bool verbose);
void dsearch_close(DSearch *s);

/* function: dsearch_cpu
 * usage: search all assignments on the CPU
 * return: true if a solution of all equations was found, which is then in
 *      solution (var_num values)
 */
bool dsearch_cpu(DSearch *s, uint64_t thread_num, bool *solution);

/* function: dsearch_layout
 * usage: layout of the GPU data if a thread block enumerates tf variables
 */
void dsearch_layout(const DSearch *s, uint32_t tf, DsLayout *layout);

/* function: dsearch_tables
 * usage: the data of one GPU launch. The variables y_tf .. y_{tf+kf-1} are
 *      given by the index of the thread block and the ones above them by sfval
 * arguments:
 *      1) s, 2) layout
 *      3) kf: log2 of the number of thread blocks
 *      4) sfval: values of the variables y_{tf+kf} ..
 *      5) thread_num: number of CPU threads
 *      6) blocks: receives 2^kf * block_words words
 *      7) top: receives top_words words, or NULL as they never change
 */
void dsearch_tables(DSearch *s, const DsLayout *layout, uint32_t kf,
                    uint64_t sfval, uint64_t thread_num, uint32_t *blocks,
                    uint32_t *top);

/* function: dsearch_check
 * usage: solve the linear system of one assignment on the CPU and test its
 *      solutions on the original equations
 * return: true if one of them is a solution
 */
bool dsearch_check(DSearch *s, uint64_t y, bool *solution);

/* number of consistent systems which dsearch_check could not enumerate */
uint64_t dsearch_skipped(const DSearch *s);

#endif /* __DSEARCH_H__ */
