/* lanczos.h: block Lanczos (Montgomery, block size 64) on the GPU, used to
 *      find linear combinations of Macaulay rows which have no non-linear
 *      terms, i.e. the left kernel of the non-linear part Mk.
 */

#ifndef __LANCZOS_H__
#define __LANCZOS_H__

#include <stdbool.h>
#include <stdint.h>

#include "macaulay.h"
#include "rmac.h"

/* function: lanczos_subsys
 * usage: compute sub-system polynomials from a Macaulay matrix
 * arguments:
 *      1) mac: Macaulay matrix with every row built as a sparse row
 *              (mac_build_rows), columns permuted so that the nl_num
 *              non-linear terms come first
 *      2) nl_num: number of non-linear terms
 *      3) lt_num: number of remaining (linear and constant) terms
 *      4) want_num: number of polynomials needed; another random start is
 *              tried (3 in total) while fewer are found
 *      5) verbose: print progress
 * return: polynomials as rows of an RMac over the lt_num linear terms, or
 *      NULL on failure. If want_num <= 64, at most 64 rows from one run
 *      (linearly dependent rows are zero); otherwise the independent rows
 *      collected from repeated runs, which may be fewer than want_num
 */
__host__ RMac *
lanczos_subsys(Macaulay *mac, const uint64_t nl_num, const uint64_t lt_num,
               const uint64_t want_num, const bool verbose);

#endif /* __LANCZOS_H__ */
