/* timing.c: implementation for timing.h
 */

#include "timing.h"

static const char *names[TM_NUM] = {
    "t_init_perm", "t_pvt", "t_build_rows", "t_pvt_transform",
    "t_rmac", "t_elim", "t_pack", "t_stripe", "t_lz_setup", "t_lanczos"
    ,"t_poly","t_search"};

static struct
{
    char path[512];
    const char *variant;
    uint64_t n, m, k, D, d;
    uint32_t seed;
    double acc[TM_NUM], t0[TM_NUM], t_init;
    int on, done;
} T;

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* runs from atexit, so it also fires on EXIT_WITH_MSG / early exit */
static void tm_write(void)
{
    FILE *f = fopen(T.path, "a+");
    if (!f)
        return;
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
    {
        fprintf(f, "variant,n,m,k,D,d,seed,status");
        for (int i = 0; i < TM_NUM; ++i){
            fprintf(f, ",%s", names[i]);
        }
        fprintf(f, ",t_prep,t_wall\n");
    }
    double prep = 0;
    for (int i = 0; i < TM_NUM; ++i){
        if(i != TM_SEARCH){
            prep += T.acc[i];
        }
    }
    fprintf(f, "%s,%lu,%lu,%lu,%lu,%lu,%u,%s", T.variant,
            (unsigned long)T.n, (unsigned long)T.m, (unsigned long)T.k,
            (unsigned long)T.D, (unsigned long)T.d, T.seed,
            T.done ? "ok" : "aborted");
    for (int i = 0; i < TM_NUM; ++i)
        fprintf(f, ",%.6f", T.acc[i]);
    fprintf(f, ",%.6f,%.6f\n", prep, now() - T.t_init);
    fclose(f);
}

void tm_init(const char *path, const char *variant, uint64_t n, uint64_t m,
             uint64_t k, uint64_t D, uint64_t d, uint32_t seed)
{
    if (!path)
        return;
    snprintf(T.path, sizeof T.path, "%s", path);
    T.variant = variant;
    T.n = n;
    T.m = m;
    T.k = k;
    T.D = D;
    T.d = d;
    T.seed = seed;
    T.t_init = now();
    T.on = 1;
    atexit(tm_write);
}
void tm_start(tm_phase p)
{
    if (T.on)
        T.t0[p] = now();
}
void tm_stop(tm_phase p)
{
    if (T.on)
        T.acc[p] += now() - T.t0[p];
}
void tm_done(void) { T.done = 1; }