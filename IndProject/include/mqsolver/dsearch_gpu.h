/* dsearch_gpu.h: the second step of Crossbred for sub-system degree d >= 2, on
 *      the GPU.
 */

#ifndef __DSEARCH_GPU_H__
#define __DSEARCH_GPU_H__

#include <stdbool.h>
#include <stdint.h>

#include "dsearch.h"

/* function: dsearch_gpu
 * usage: search all assignments of the enumerated variables on the GPU. As in
 *      the search for d = 1, the variables are split into those enumerated in
 *      Gray code order inside the kernel, those given by the index of the thread
 *      (here: thread block) and those which the host loops over
 * arguments:
 *      1) s: the search
 *      2) kfnum: log2 of the thread blocks per launch, 0 to choose
 *      3) sfnum: variables to loop over on the host, 0 to choose
 *      4) mbcap: candidates which one launch can report, 0 for the default
 *      5) thread_num: CPU threads which prepare the next launch
 *      6) verbose: print the configuration and progress
 *      7) solution: receives the values of all variables if one is found
 *      8) found: set to true if a solution was found
 * return: false if the search does not fit the GPU, in which case nothing has
 *      been searched
 */
bool dsearch_gpu(DSearch *s, uint32_t kfnum, uint64_t sfnum, uint64_t mbcap,
                 uint64_t thread_num, bool verbose, bool *solution,
                 bool *found);

#endif /* __DSEARCH_GPU_H__ */
