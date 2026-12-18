#ifndef __TIMING_H__
#define __TIMING_H__
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef enum
{
    TM_INIT_PERM,
    TM_PVT,
    TM_BUILD_ROWS,
    TM_PVT_TRANSFORM,
    TM_RMAC,
    TM_ELIM,
    TM_PACK,
    TM_STRIPE,
    TM_LZ_SETUP,
    TM_LANCZOS,
    TM_POLY,
    TM_SEARCH,
    TM_NUM
} tm_phase;

/* path == NULL disables everything (all calls become no-ops) */
void tm_init(const char *path, const char *variant, uint64_t n, uint64_t m,
             uint64_t k, uint64_t D, uint64_t d, uint32_t seed);
void tm_start(tm_phase p);
void tm_stop(tm_phase p); /* accumulates: batches add up */
void tm_done(void);       /* marks the run as completed (status = ok) */
#endif