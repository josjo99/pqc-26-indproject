/* macaulay.c: implementation of structure Macaulay
 */

#include "macaulay.h"
#include "drow.h"

/* function: mac_memsize
 * usage: compute the size of memory block needed for sparse Macaulay
 * arguments:
 *      1) eq_num: number of equations in the original MQ system
 *      2) var_num: number of variables in the original MQ system
 *      3) deg: degree of the Macaulay matrix
 * return: the size of memory needed in bytes
 */
inline uint64_t mac_memsize(const uint64_t eq_num, const uint64_t var_num,
                            const uint64_t deg, const uint64_t deg_eq)
{
  // assert(deg == 3 || 4 == deg);

  const uint64_t mac_eq_num = mac_row_num(eq_num, var_num, deg, deg_eq);
  const uint64_t mq_term_num = sum_binom(var_num, deg_eq);

  uint64_t memsize = sizeof(Macaulay) + sizeof(MacRow) * mac_eq_num;
  return memsize + mac_eq_num * mq_term_num * sizeof(uint32_t);
}

/* function: mac_create
 * usage: create a macaulay matrix container
 * arguments:
 *      1) eq_num: number of equations in the original MQ system
 *      2) var_num: number of variables in the original MQ system
 *      3) deg: degree of the Macaulay matrix
 * return: a pointer to structure Macaulay
 */
Macaulay *mac_create(const uint64_t eq_num, const uint64_t var_num,
                     const uint64_t deg, const uint64_t deg_eq)
{
  // assert(3 == deg || 4 == deg);

  const uint64_t mac_eq_num = mac_row_num(eq_num, var_num, deg, deg_eq);
  Macaulay *mac =
      (Macaulay *)malloc(sizeof(Macaulay) + sizeof(MacRow) * mac_eq_num);

  if (NULL == mac)
  {
    return NULL;
  }

  mac->mq_eq_num = eq_num;
  mac->eq_num = mac_eq_num;
  mac->var_num = var_num;
  mac->deg = deg;
  mac->mq_deg_eq = deg_eq;
  mac->term_num = mac_col_num(var_num, deg);

  mac->mem_blk = NULL;
  mac->dmem_blk = NULL;
  mac->cmem_blk = NULL;

  for (uint64_t i = 0; i < mac_eq_num; ++i)
  {
    mac->eqs[i].term_num = 0;
    mac->eqs[i].row.s = NULL;
    mac->eqs[i].row_id = i;
  }

  return mac;
}

/* function: mac_free
 * usage: release a structure Macaulay
 * arguments:
 *      1) mac: pointer to structure Macaulay
 * return: void
 */
inline void mac_free(Macaulay *mac)
{
  if (mac->dmem_blk)
  {
    free(mac->dmem_blk);
  }

  if (mac->cmem_blk)
  {
    free(mac->cmem_blk);
  }

  if (mac->mem_blk)
  {
    free(mac->mem_blk);
  }
  free(mac);
}

/* function: mac_drow_memsize
 * usage: compute how much memory is needed for dense rows
 * argument:
 *      1) term_num: number of terms in a Macaulay
 *      2) drow_num: number of dense rows, which is the number of missing pivots
 * return: memory size in bytes
 */
inline uint64_t mac_drow_memsize(const uint64_t term_num,
                                 const uint64_t drow_num)
{
  return drow_num * sizeof(uint64_t) * drow_slots_num(term_num);
}

/* function: mac_to_drow
 * usage: transform a row from sparse format into dense format
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) idx: index of the row
 *      3) mem: memory block for the dense row, should be all zero
 * return: void
 */
static inline void mac_to_drow(Macaulay *mac, const uint64_t idx,
                               uint64_t *const mem)
{

  for (uint64_t i = 0; i < mac->eqs[idx].term_num; ++i)
  {
    drow_set_at(mem, mac->eqs[idx].row.s[i]);
  }

  mac->eqs[idx].term_num = MAC_DROW;
  mac->eqs[idx].row.d = mem;
}

/* ===========================================================================
 *                              Compact row
 * ===========================================================================
 */

/* function: crow_slot_num
 * usage: given the number of terms in MQ system, compute the number of
 *      uint64_t needed for a compact row
 * arguments:
 *      1) mq_tnum: the number of terms in original MQ system, without x^2
 *      2) mq_term_ratio: the ratio of terms present in an eq in the original
 *              MQ system
 * return: slot number
 */
static inline uint64_t crow_slot_num(const uint64_t mq_tnum,
                                     const double mq_term_ratio)
{
  return 1 + (uint64_t)(mq_tnum * 2 * mq_term_ratio);
}

/* function: crow_idx
 * usage: given the slot idx, return the address to the index for the
 *      monomials in a drow
 * arguments:
 *      1) crow: pointer to the compact row
 *      2) idx: slot index
 * return: address to the slot index where the 64 monomials should be
 *      stored in a drow
 */
static inline uint64_t *crow_idx(uint64_t *const crow, const uint64_t idx)
{
  return crow + 1 + 2 * idx;
}

/* function: crow_mono
 * usage: given the slot idx, address to the monomials stored in the slot
 * arguments:
 *      1) crow: pointer to the compact row
 *      2) idx: slot index
 * return: address to the uint64_t representing the 64 monomials stored
 *      in the slot
 */
static inline uint64_t *crow_mono(uint64_t *const crow, const uint64_t idx)
{
  return crow + 1 + 2 * idx + 1;
}

/* function: crow_snum
 * usage: return the address to the number of slots in a compact row
 * arguments:
 *      1) crow: pointer to the compact row
 * return: address to the number of slots in the crow
 */
static inline uint64_t *crow_snum(uint64_t *const crow) { return crow; }

/* function: mac_crow_memsize
 * usage: compute how much memory is needed for compact rows
 * argument:
 *      1) mq_term_num: number of terms in the original MQ system, without x^2
 *      2) crow_num: number of compact rows, which is the number of pivots
 *              found already
 *      3) mq_term_ratio: the ratio of terms present in an eq in the original
 *              MQ system
 * return: memory size in bytes
 */
inline uint64_t mac_crow_memsize(const uint64_t mq_term_num,
                                 const uint64_t crow_num,
                                 const double mq_term_ratio)
{
  return crow_num * crow_slot_num(mq_term_num, mq_term_ratio) *
         sizeof(uint64_t);
}

/* function: mac_to_crow
 * usage: transform a row from sparse format into compact format
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) idx: index of the row
 *      3) mem: memory block for the compact row
 *      4) cr_slot_num: max number of slots in the crow
 *      4) drow: a drow
 *      5) dr_slot_num: number of slots in a drow
 * return: void
 */
static inline void mac_to_crow(Macaulay *mac, const uint64_t idx,
                               uint64_t *const mem, const uint64_t cr_slot_num,
                               uint64_t *const drow,
                               const uint64_t dr_slot_num)
{
  memset(drow, 0x0, sizeof(uint64_t) * dr_slot_num);

  for (uint64_t i = 0; i < mac->eqs[idx].term_num; ++i)
  {
    drow_set_at(drow, mac->eqs[idx].row.s[i]);
  }

  uint64_t cursor = 0;
  for (uint64_t i = 0; i < dr_slot_num; ++i)
  {
    if (drow[i])
    {
      *crow_idx(mem, cursor) = i;
      *crow_mono(mem, cursor) = drow[i];
      ++cursor;

      if (cursor >= cr_slot_num)
      {
        EXIT_WITH_MSG("[!] the ratio of present MQ terms is higher"
                      " than specified\n");
      }
    }
  }

  *crow_snum(mem) = cursor;

  mac->eqs[idx].term_num = MAC_CROW;
  mac->eqs[idx].row.c = mem;
}

/* function: mac_max_independant_rows
 * usage: given the number of variables and equations in the original MQ
 *      system, compute the maximal number of independant rows in the Macaulay matrix.
 * arguments:
 *      1) eq_num: number of equations
 *      2) var_num: number of variables
 *      3) deg: degree of the Macaulay matrix
 *      4) deg_eq: degree of the equations in the system
 * return: the maximal number of independant rows
 */
inline uint64_t mac_max_independent_row_num(const uint64_t eq_num, const uint64_t var_num, const uint64_t deg, const uint64_t deg_eq)
{
  int64_t rol_num = 0;
  for (uint64_t j = 1; j <= deg / deg_eq; j++)
  {
    rol_num += (j % 2 == 0 ? -1 : 1) * binom(eq_num + j - 1, j) * sum_binom(var_num, deg - (deg_eq * j));
  }
  assert(rol_num > 0);
  return (uint64_t)rol_num;
}

/* function: mac_row_num
 * usage: given the number of variables and equations in the original MQ
 *      system, compute the number of rows in the Macaulay matrix.
 * arguments:
 *      1) eq_num: number of equations
 *      2) var_num: number of variables
 *      3) deg: degree of the Macaulay matrix
 *      4) deg_eq: degree of the equations in the system
 * return: the number of rows
 */
inline uint64_t mac_row_num(const uint64_t eq_num, const uint64_t var_num,
                            const uint64_t deg, const uint64_t deg_eq)
{
  assert(2 <= deg);
  int64_t row_num = 0;

  row_num = eq_num * sum_binom(var_num, deg - deg_eq);

  assert(row_num > 0);
  return (uint64_t)row_num;
}

/* function: mac_col_num
 * usage: given the number of variables and degree of the Macaulay matrix,
 *      compute the number of columns in the Macaulay matrix.
 * arguments:
 *      1) var_num: number of variables
 *      2) deg: degree of the Macaulay matrix
 * return: the number of columns
 */
inline uint64_t mac_col_num(const uint64_t var_num, const uint64_t deg)
{
  // assert(3 == deg || 4 == deg);
  return sum_binom(var_num, deg);
}

/* function: mac_nl_num
 * usage: given the number of variables to fix, compute the number of
 *      non-linear terms in the remaining variables x1, x2, ... xk that prevent
 *      the remaining system from being linear.
 * arguments:
 *      1) var_num: the number of variables
 *      2) deg: the degree of the Macualay matrix, can be 3 or 4
 *      3) kvar_num: the number of variable to keep
 * return: the number of non-linear terms in x1 ~ xk
 */
uint64_t mac_nl_num(const uint64_t var_num, const uint64_t deg,
                    const uint64_t kvar_num)
{
  PRINTF_STAMP("\t\tdeg:%" PRIu64 "\n", deg);
  assert(deg >= 2);

  const uint64_t fix_var_num = var_num - kvar_num;

  // number of terms
  uint64_t count = sum_binom(var_num, deg) - sum_binom(fix_var_num, deg) - kvar_num * sum_binom(fix_var_num, deg - 1);
  return count;
}

/* A sub-routine of mac_init_perm, given square free equation, fill it into the
 * bottom of Macaulay matrix
 */
static inline void
cpy_eq_perm(const bool *__restrict__ src,
            const uint64_t mq_term_num, const uint64_t mac_term_num,
            const uint64_t *const __restrict__ idx_map,
            uint64_t *const __restrict__ clz)
{
  uint64_t lz = UINT64_MAX;
  for (uint64_t i = 0; i < mq_term_num; ++i)
  {
    if (!src[mq_term_num - 1 - i])
    {
      continue;
    }
    const uint64_t d = idx_map[mac_term_num - 1 - i];
    if (d < lz)
    {
      lz = d;
    }
  }
  *clz = lz;
}

/*
 */
void first_combination(uint64_t *c, uint64_t k)
{
  for (uint64_t i = 0; i < k; ++i)
  {
    c[i] = i;
  }
}

/*
 */
static inline bool next_comb(uint64_t *c, uint64_t k, uint64_t n)
{
  uint64_t i = 0;
  while (i < k)
  {
    uint64_t upper = (i + 1 < k) ? c[i + 1] : n;
    if (c[i] + 1 < upper)
    {
      c[i]++;
      for (uint64_t j = 0; j < i; ++j)
      {
        c[j] = j;
      }
      return true;
    }
    ++i;
  }
  return false;
}

/*
 */
static inline uint64_t mono_union(uint64_t *const __restrict__ dst, const uint64_t *const __restrict__ src1, const uint64_t deg1, const uint64_t *const __restrict__ src2, const uint64_t deg2)
{
  uint64_t i = 0, j = 0, k = 0;

  while (i < deg1 && j < deg2)
  {
    if (src1[i] < src2[j])
    {
      dst[k++] = src1[i++];
    }
    else if (src1[i] > src2[j])
    {
      dst[k++] = src2[j++];
    }
    else
    {
      dst[k++] = src1[i++];
      ++j;
    }
  }

  while (i < deg1)
  {
    dst[k++] = src1[i++];
  }

  while (j < deg2)
  {
    dst[k++] = src2[j++];
  }

  return k;
}

/* function: cmp_indices
 * usage: compute the new indices of all monomial with degree <= d based on one
 *      multiplier
 * arguments:
 *      1) new_indices: container for the new indices
 *      2) var_num: number of variables in the system
 *      3) deg: degree of the Macaulay matrix
 *      4) var_idx: for multiplier x_{var_idx+1}
 * return: void
 */

static void cmp_indices(uint64_t *new_indices, const uint64_t var_num,
                        const uint64_t deg, const uint64_t mq_deg,
                        const uint64_t *const __restrict__ mul_indices,
                        const uint64_t mul_deg, const uint64_t mq_term_num,
                        const uint64_t mac_term_num)
{
  uint64_t src_idx = mac_term_num - mq_term_num;
  uint64_t src_indices[deg];
  uint64_t indices[deg];

  // degree mq_deg monomials down to the constant
  for (uint64_t i = 0; i <= mq_deg; ++i)
  {
    const uint64_t src_deg = mq_deg - i;
    for (uint64_t j = 0; j < src_deg; ++j)
    {
      src_indices[j] = j;
    }

    do
    {
      const uint64_t new_deg = mono_union(indices, mul_indices, mul_deg, src_indices, src_deg);
      new_indices[src_idx++] = mono_idx(deg, var_num, indices, new_deg);
    } while (next_comb(src_indices, src_deg, var_num));
  }

  assert(src_idx == mac_term_num);
}

/* A sub-routine for mac_init_perm */
static inline void
muleq_perm(const bool *const __restrict__ src,
           const uint64_t mq_term_num, const uint64_t mac_term_num,
           const uint64_t *const __restrict__ indices,
           const uint64_t *const __restrict__ idx_map,
           uint64_t *const __restrict__ clz, bool *const __restrict__ flags)
{

  uint64_t cols[mq_term_num];
  uint64_t cnt = 0;

  // x^2 = x collisions
  for (uint64_t i = 0; i < mq_term_num; ++i)
  {
    if (!src[mq_term_num - 1 - i])
    {
      continue;
    }
    const uint64_t d = idx_map[indices[mac_term_num - 1 - i]];
    flags[d] = !flags[d];
    cols[cnt++] = d;
  }

  uint64_t lz = mac_term_num;
  for (uint64_t i = 0; i < cnt; ++i)
  {
    const uint64_t d = cols[i];
    if (flags[d])
    {
      if (d < lz)
      {
        lz = d;
      }
      flags[d] = false;
    }
  }
  *clz = lz;
}

/* function: mac_init_perm
 * usage: given a Macaulay matrix container and a MQ system, compute the
 *      Macaulay matrix and permute the columns s.t. non-linear terms are
 *      move to the front and linear terms in the back. The permutation is
 *      stable. The function also records the index of the first non-zero
 *      entry in each row.
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) mqsys: pointer to the input MQ system
 *      3) eq_num: number of equations in the MQ system
 *      4) var_num: number of variables in the MQ system
 *      5) term_num: number of terms in the MQ system, without x_i^2
 *      6) idx_map: an array representing the permutation, idx_map[i] stores
 *              the permuted position for column i
 *      7) clz: container for recording the indices of the first non-zero
 *              entries
 * return: void
 */
void mac_init_perm(Macaulay *mac, bool *mqsys, const uint64_t eq_num,
                   const uint64_t var_num, const uint64_t term_num,
                   const uint64_t *const __restrict__ idx_map,
                   uint64_t *const __restrict__ clz)
{
  assert(var_num == mac->var_num);
  assert(eq_num == mac->mq_eq_num);
  assert(2 <= mac->deg);

  uint64_t deg_eq = mac->mq_deg_eq;

  // init all entries to UINT64_MAX
  memset(clz, 0xFF, mac->eq_num * sizeof(uint64_t));
  // PRINTF_STAMP("\t\tno of terms in Macaulay matrix: %" PRIu64 " \n", mac->term_num);
  bool *flags = SMALLOC(bool, mac->term_num);
  memset(flags, 0x0, mac->term_num * sizeof(bool));

  uint64_t *indices = SMALLOC(uint64_t, mac->term_num);
  uint64_t dest_eq_idx = 0;
  uint64_t *combinations = SMALLOC(uint64_t, mac->deg);

  // reduce the original system
  for (int64_t k = (int64_t)mac->deg - deg_eq; k >= 1; --k) // TODO: change 2 to d
  {
    if ((uint64_t)k > var_num)
    {
      continue;
    }

    first_combination(combinations, (uint64_t)k);

    do
    {
      cmp_indices(indices, mac->var_num, mac->deg, deg_eq, combinations, (uint64_t)k, term_num, mac->term_num);
      for (uint64_t eq_idx = 0; eq_idx < eq_num; ++eq_idx)
      {
        muleq_perm(mqsys + term_num * eq_idx, term_num,
                   mac->term_num, indices, idx_map, clz + dest_eq_idx, flags);
        ++dest_eq_idx;
      }
    } while (next_comb(combinations, (uint64_t)k, var_num));
  }
  for (uint64_t eq_idx = 0; eq_idx < eq_num; ++eq_idx)
  {
    cpy_eq_perm(mqsys + term_num * eq_idx, term_num,
                mac->term_num, idx_map, clz + dest_eq_idx);
    ++dest_eq_idx;
  }

  assert(dest_eq_idx == mac->eq_num);

  free(combinations);
  free(indices);
  free(flags);
}

/* function: mac_at
 * usage: return the entry given its position
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) row_idx: row index
 *      3) col_idx: column index
 * return: the bit at the given position
 */
inline bool mac_at(Macaulay *mac, const uint64_t row_idx,
                   const uint64_t col_idx)
{

  if (MAC_DROW == mac->eqs[row_idx].term_num)
  {
    return drow_at(mac->eqs[row_idx].row.d, col_idx);
  }

  if (MAC_CROW == mac->eqs[row_idx].term_num)
  {
    uint64_t slot_idx = drow_slot_idx(col_idx);

    for (uint64_t i = 0; i < *crow_snum(mac->eqs[row_idx].row.c); ++i)
    {
      if (*crow_idx(mac->eqs[row_idx].row.c, i) == slot_idx)
      {
        uint64_t mono = *crow_mono(mac->eqs[row_idx].row.c, i);
        return (mono >> drow_slot_offset(col_idx)) & 0x1UL;
      }
      else if (*crow_idx(mac->eqs[row_idx].row.c, i) > slot_idx)
      {
        return false;
      }
    }

    return false;
  }

  if (mac->eqs[row_idx].term_num <= 16)
  {
    for (uint64_t i = 0; i < mac->eqs[row_idx].term_num; ++i)
    {
      if (col_idx == mac->eqs[row_idx].row.s[i])
      {
        return true;
      }
      else if (col_idx < mac->eqs[row_idx].row.s[i])
      {
        break;
      }
    }
  }
  else
  {
    // bsearch
    uint64_t left = 0;
    uint64_t right = mac->eqs[row_idx].term_num;

    while (left < right)
    {
      uint64_t mid = left + (right - left) / 2;
      uint64_t mid_val = mac->eqs[row_idx].row.s[mid];

      if (col_idx == mid_val)
      {
        return true;
      }
      else if (col_idx < mid_val)
      {
        right = mid;
      }
      else
      {
        left = mid + 1;
      }
    }
  }
  return false;
}

/* function: mac_zrow
 * usage: check if a row is all zeros
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) row_idx: row index
 * return: true if the row is all zero, otherwise false
 */
inline bool mac_zrow(Macaulay *mac, const uint64_t row_idx)
{
  if (MAC_CROW == mac->eqs[row_idx].term_num)
  {
    return (0 == *crow_snum(mac->eqs[row_idx].row.c));
  }

  if (MAC_DROW != mac->eqs[row_idx].term_num)
  {
    return (0 == mac->eqs[row_idx].term_num);
  }

  for (uint64_t i = 0; i < drow_slots_num(mac->term_num); ++i)
  {
    if (mac->eqs[row_idx].row.d[i])
    {
      return false;
    }
  }

  return true;
}

/* function: mac_row_clz
 * usage: count the number of leading zero monomials in a row
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) row_idx: row index
 * return: the number of leading zero monomials
 */
inline uint64_t mac_row_clz(Macaulay *mac, const uint64_t row_idx)
{
  if (MAC_CROW == mac->eqs[row_idx].term_num)
  {
    uint64_t lz = *crow_idx(mac->eqs[row_idx].row.c, 0) * 64;
    return __builtin_clzll(*crow_mono(mac->eqs[row_idx].row.c, 0)) + lz;
  }

  if (MAC_DROW != mac->eqs[row_idx].term_num)
  {
    return mac->eqs[row_idx].row.s[0];
  }

  uint64_t i;
  for (i = 0; i < drow_slots_num(mac->term_num); ++i)
  {
    if (mac->eqs[row_idx].row.d[i])
    {
      break;
    }
  }

  return i * 64 + __builtin_clzll(mac->eqs[row_idx].row.d[i]);
}

/* function: mac_nl_indices
 * usage: given the number of variables to keep, compute the indices of the
 *      non-linear terms
 * arguments:
 *      1) mac: pointer to structure Macaulay
 *      2) indices: container for the indices, must be able to hold at least
 *              the number of non-linear terms
 *      3) kvar_num: number of variables to keep
 * return: void
 */
void mac_nl_indices(Macaulay *mac, uint64_t *indices, const uint64_t kvar_num)
{
  uint64_t cursor = 0;
  uint64_t col_idx = 0;
  uint64_t bound = 0;

  if (4 == mac->deg)
  { // degree 4 monomials
    for (uint64_t c = 0; c < binom(kvar_num, 4); ++c)
    {
      indices[cursor++] = col_idx++;
    }

    for (uint64_t i = kvar_num; i < mac->var_num; ++i)
    {
      for (uint64_t c = 0; c < binom(kvar_num, 3); ++c)
      {
        indices[cursor++] = col_idx++;
      }

      for (uint64_t j = kvar_num; j < i; ++j)
      {

        bound = binom(kvar_num, 2);
        for (uint64_t c = 0; c < bound; ++c)
        {
          indices[cursor++] = col_idx++;
        }

        col_idx += binom(j, 2) - bound;
      }
    }
  }

  // degree 3 monomials
  for (uint64_t c = 0; c < binom(kvar_num, 3); ++c)
  {
    indices[cursor++] = col_idx++;
  }

  for (uint64_t i = kvar_num; i < mac->var_num; ++i)
  {
    bound = binom(kvar_num, 2);
    for (uint64_t c = 0; c < bound; ++c)
    {
      indices[cursor++] = col_idx++;
    }

    col_idx += binom(i, 2) - bound;
  }

  // degree 2 monomials
  bound = binom(kvar_num, 2);
  for (uint64_t c = 0; c < bound; ++c)
  {
    indices[cursor++] = col_idx++;
  }
}

/* function: mac_sep_indices
 * usage: given the number of variables to keep, separate the indices of the
 *      linear and non-linear terms into two sorted groups
 * arguments:
 *      1) deg: degree of the Macaulay matrix
 *      2) deg_eq: degree of the equations
 *      3) var_num: number of variables
 *      4) nl_indices: container for the indices, must be able to hold at
 *         least the number of non-linear terms
 *      5) l_indices: container for linear
 *         terms
 *      6) kvar_num: number of variables to keep
 * return: void
 */
void mac_sep_indices(const uint64_t deg, const uint64_t deg_eq, const uint64_t var_num,
                     uint64_t *const __restrict__ nl_indices,
                     uint64_t *const __restrict__ l_indices,
                     const uint64_t kvar_num)
{
  assert(deg >= 2);
  uint64_t nl_cursor = 0;
  uint64_t l_cursor = 0;
  uint64_t col_idx = 0;
  uint64_t *combinations = SMALLOC(uint64_t, deg);
  PRINTF_STAMP("\t\tindices seperation start\n");

  for (uint64_t mono_deg = deg; mono_deg >= 2; --mono_deg)
  {
    if (mono_deg > var_num)
    {
      continue;
    }

    first_combination(combinations, mono_deg);

    do
    {
      uint64_t low = 0;
      while (low < mono_deg && combinations[low] < kvar_num)
      {
        ++low;
      }

      if (low >= 2)
      {
        nl_indices[nl_cursor++] = col_idx++;
      }
      else
      {
        l_indices[l_cursor++] = col_idx++;
      }
    } while (next_comb(combinations, mono_deg, var_num));
  }
  // if (4 == deg)
  // {
  //   // degree 4 monomials
  //   for (uint64_t i = 3; i < kvar_num; ++i)
  //   {
  //     for (uint64_t j = 2; j < i; ++j)
  //     {
  //       for (uint64_t k = 1; k < j; ++k)
  //       {
  //         for (uint64_t l = 0; l < k; ++l)
  //         {
  //           nl_indices[nl_cursor++] = col_idx++;
  //         }
  //       }
  //     }
  //   }

  //   for (uint64_t i = kvar_num; i < var_num; ++i)
  //   {
  //     for (uint64_t j = 2; j < kvar_num; ++j)
  //     {
  //       for (uint64_t k = 1; k < j; ++k)
  //       {
  //         for (uint64_t l = 0; l < k; ++l)
  //         {
  //           nl_indices[nl_cursor++] = col_idx++;
  //         }
  //       }
  //     }

  //     for (uint64_t j = kvar_num; j < i; ++j)
  //     {
  //       for (uint64_t k = 1; k < kvar_num; ++k)
  //       {
  //         for (uint64_t l = 0; l < k; ++l)
  //         {
  //           nl_indices[nl_cursor++] = col_idx++;
  //         }
  //       }

  //       for (uint64_t k = kvar_num; k < j; ++k)
  //       {
  //         for (uint64_t l = 0; l < k; ++l)
  //         {
  //           l_indices[l_cursor++] = col_idx++;
  //         }
  //       }
  //     }
  //   }
  // }

  // // degree 3 monomials
  // for (uint64_t i = 2; i < kvar_num; ++i)
  // {
  //   for (uint64_t j = 1; j < i; ++j)
  //   {
  //     for (uint64_t k = 0; k < j; ++k)
  //     {
  //       nl_indices[nl_cursor++] = col_idx++;
  //     }
  //   }
  // }

  // for (uint64_t i = kvar_num; i < var_num; ++i)
  // {
  //   for (uint64_t j = 1; j < kvar_num; ++j)
  //   {
  //     for (uint64_t k = 0; k < j; ++k)
  //     {
  //       nl_indices[nl_cursor++] = col_idx++;
  //     }
  //   }

  //   for (uint64_t j = kvar_num; j < i; ++j)
  //   {
  //     for (uint64_t k = 0; k < j; ++k)
  //     {
  //       l_indices[l_cursor++] = col_idx++;
  //     }
  //   }
  // }

  // // degree 2 monomials
  // for (uint64_t i = 1; i < kvar_num; ++i)
  // {
  //   for (uint64_t j = 0; j < i; ++j)
  //   {
  //     nl_indices[nl_cursor++] = col_idx++;
  //   }
  // }

  // for (uint64_t i = kvar_num; i < var_num; ++i)
  // {
  //   for (uint64_t j = 0; j < i; ++j)
  //   {
  //     l_indices[l_cursor++] = col_idx++;
  //   }
  // }

  // linear and constant terms
  for (uint64_t i = 0; i < var_num + 1; ++i)
  {
    l_indices[l_cursor++] = col_idx++;
  }
  free(combinations);
}

/* function: mac_idx_map
 * usage: given the sorted indices of the linear and non-linear terms, compute
 *      the final position of each column
 * arguments:
 *      1) idx_map: container for the map, must be at least as large as the
 *              number of Macaulay terms
 *      2) nl_indices: indices of non-linear terms
 *      3) l_indices: indices of linear terms
 *      4) nlt_num: number of non-linear terms
 *      5) lt_num: number of linear terms
 * return: void
 */
void mac_idx_map(uint64_t *const __restrict__ idx_map,
                 const uint64_t *const __restrict__ nl_indices,
                 const uint64_t *const __restrict__ l_indices,
                 const uint64_t nlt_num, const uint64_t lt_num)
{
  PRINTF_STAMP("\t\tmac idx map start\n");
  for (uint64_t i = 0; i < nlt_num; ++i)
  {
    idx_map[nl_indices[i]] = i;
  }

  for (uint64_t i = 0; i < lt_num; ++i)
  {
    idx_map[l_indices[i]] = nlt_num + i;
  }
  PRINTF_STAMP("\t\tmac idx map end\n");
}

static inline void swap_rows(Macaulay *mac, const uint64_t row1,
                             const uint64_t row2)
{
  MacRow tmp = mac->eqs[row1];
  mac->eqs[row1] = mac->eqs[row2];
  mac->eqs[row2] = tmp;
}

/* perform row reduction on a dense row with a sparse row */
static inline void reduc_with_srow(Macaulay *mac, const uint64_t didx,
                                   const uint64_t sidx)
{

  for (uint64_t i = 0; i < mac->eqs[sidx].term_num; ++i)
  {
    drow_toggle_at(mac->eqs[didx].row.d, mac->eqs[sidx].row.s[i]);
  }
}

/* perform row reduction on a dense row with a compact row */
static inline void reduc_with_crow(Macaulay *mac, const uint64_t didx,
                                   const uint64_t cidx)
{

  for (uint64_t i = 0; i < *crow_snum(mac->eqs[cidx].row.c); ++i)
  {
    uint64_t idx = *crow_idx(mac->eqs[cidx].row.c, i);
    uint64_t mono = *crow_mono(mac->eqs[cidx].row.c, i);
    mac->eqs[didx].row.d[idx] ^= mono;
  }
}

/* A sub-routine of mac_calc_rmac, the container(dst) must be all zero */
static inline void pack_drow(uint64_t *const __restrict__ dst,
                             const uint64_t *const __restrict__ drow,
                             const uint32_t *const __restrict__ pidx,
                             const uint64_t mpvt_num, const uint64_t nltnum,
                             const uint64_t ltnum)
{

  // missing pivots
  for (uint64_t i = 0; i < mpvt_num; ++i)
  {
    if (drow_at(drow, pidx[i]))
    {
      drow_set_at(dst, i);
    }
  }

  // linear terms
  for (uint64_t i = 0; i < ltnum; ++i)
  {
    if (drow_at(drow, nltnum + i))
    {
      drow_set_at(dst, mpvt_num + i);
    }
  }
}

/* arguments for worker thread of mac_calc_rmac */
typedef struct
{
  Macaulay *mac;
  const uint32_t *drows;
  uint64_t start;
  uint64_t piv;
  uint64_t begin;
  uint64_t end;
} crmac_arg;

/* worker thread of mac_calc_rmac */
static void reduc_drow(void *dummy)
{
  crmac_arg *arg = (crmac_arg *)dummy;

  for (uint64_t i = arg->begin; i < arg->end; ++i)
  {
    uint64_t eq = arg->drows[i];

    for (uint64_t j = arg->start; j < arg->piv; ++j)
    {
      if (drow_at(arg->mac->eqs[eq].row.d, j))
      {
        reduc_with_crow(arg->mac, eq, j);
      }
    }
  }
}

/* arguments for worker thread of mac_calc_rmac */
typedef struct
{
  Macaulay *mac;
  const uint32_t *drows;
  uint64_t drow_num;
  RMac *rmac;
  uint64_t ltnum;
  uint64_t begin;
  uint64_t end;
} cdr_arg;

/* worker thread of mac_calc_rmac */
static void compact_drow(void *dummy)
{
  cdr_arg *arg = (cdr_arg *)dummy;

  for (uint64_t i = arg->begin; i < arg->end; ++i)
  {
    pack_drow(rmac_row(arg->rmac, i), arg->mac->eqs[arg->drows[i]].row.d,
              arg->drows, arg->drow_num, arg->mac->term_num - arg->ltnum,
              arg->ltnum);
  }
}

/* arguments for worker thread of mac_calc_rmac */
typedef struct
{
  Macaulay *mac;
  const uint32_t *drows;
  uint64_t start;
  uint64_t end;
  uint64_t nltnum;
} alf_arg;

/* worker thread of mac_calc_rmac */
static void reduc_drow_all_found(void *dummy)
{
  alf_arg *arg = (alf_arg *)dummy;

  for (uint64_t d = arg->start; d < arg->end; ++d)
  {
    uint64_t eq = arg->drows[d];

    // check each non-linear term in the eq
    for (uint64_t i = 0; i < arg->nltnum; ++i)
    {
      if (drow_at(arg->mac->eqs[eq].row.d, i))
      {
        reduc_with_crow(arg->mac, eq, i);
      }
    }
  }
}

/* function: mac_calc_rmac
 * usage: perform row reduction on the left sub-matrix to compute the
 *      sub-system. The Macaulay matrix must be pivoted.
 * arguments:
 *      1) s: pointer to structure RMac
 *      2) mac: pointer to structure Macaulay
 *      3) ltnum: number of linear terms
 *      4) drows: indices of the dense rows
 *      5) drow_num: number of dense pivot rows
 *      6) keq_num: number equations to keep as sub-system candidates
 *      7) tpool: pointer to structure threadpool_t
 * return: void
 */
void mac_calc_rmac(RMac *s, Macaulay *mac, const uint64_t ltnum,
                   const uint32_t *const __restrict__ drows,
                   const uint64_t drow_num, const uint64_t keq_num,
                   threadpool_t *const tpool)
{

  crmac_arg *const argpool = SMALLOC(crmac_arg, tpool->thread_count);
  cdr_arg *const cargpool = SMALLOC(cdr_arg, tpool->thread_count);
  alf_arg *afargpool = SMALLOC(alf_arg, tpool->thread_count);
  uint64_t chunk_size = (drow_num + keq_num) / tpool->thread_count;

  if (drow_num)
  {
    // eliminate pivot terms that were found during pivoting
    uint64_t start = 0;
    for (uint64_t d = 0; d < drow_num; ++d)
    {
      uint64_t piv = drows[d];

      for (int i = 0; i < tpool->thread_count - 1; ++i)
      {
        argpool[i].mac = mac;
        argpool[i].drows = drows;
        argpool[i].start = start;
        argpool[i].piv = piv;
        argpool[i].begin = i * chunk_size;
        argpool[i].end = (i + 1) * chunk_size;

        if (threadpool_add(tpool, reduc_drow, argpool + i, 0))
        {
          EXIT_WITH_MSG("[!] failed to add worker to thread pool\n");
        }
      }

      argpool[tpool->thread_count - 1].mac = mac;
      argpool[tpool->thread_count - 1].drows = drows;
      argpool[tpool->thread_count - 1].start = start;
      argpool[tpool->thread_count - 1].piv = piv;
      argpool[tpool->thread_count - 1].begin =
          (tpool->thread_count - 1) * chunk_size;
      argpool[tpool->thread_count - 1].end = drow_num + keq_num;

      if (threadpool_add(tpool, reduc_drow, argpool + (tpool->thread_count - 1),
                         0))
      {
        EXIT_WITH_MSG("[!] failed to add worker to thread pool\n");
      }

      if (threadpool_join(tpool, 0))
      {
        EXIT_WITH_MSG("[!] failed to join thread pool\n");
      }

      start = piv + 1;
    }
  }
  else
  { // all pivot rows were found
    chunk_size = s->eq_num / tpool->thread_count;

    for (int i = 0; i < tpool->thread_count - 1; ++i)
    {
      afargpool[i].mac = mac;
      afargpool[i].drows = drows;
      afargpool[i].start = i * chunk_size;
      afargpool[i].end = (i + 1) * chunk_size;
      afargpool[i].nltnum = mac->term_num - ltnum;

      if (threadpool_add(tpool, reduc_drow_all_found, afargpool + i, 0))
      {
        EXIT_WITH_MSG("[!] failed to add worker to thread pool\n");
      }
    }

    afargpool[tpool->thread_count - 1].mac = mac;
    afargpool[tpool->thread_count - 1].drows = drows;
    afargpool[tpool->thread_count - 1].start =
        (tpool->thread_count - 1) * chunk_size;
    afargpool[tpool->thread_count - 1].end = s->eq_num;
    afargpool[tpool->thread_count - 1].nltnum = mac->term_num - ltnum;

    if (threadpool_add(tpool, reduc_drow_all_found,
                       afargpool + tpool->thread_count - 1, 0))
    {
      EXIT_WITH_MSG("[!] failed to add worker to thread pool\n");
    }

    if (threadpool_join(tpool, 0))
    {
      EXIT_WITH_MSG("[!] failed to join thread pool\n");
    }
  }

  chunk_size = (drow_num + keq_num) / tpool->thread_count;
  // pact dense rows into a matrix of smaller dimensions
  for (int i = 0; i < tpool->thread_count - 1; ++i)
  {
    cargpool[i].mac = mac;
    cargpool[i].drows = drows;
    cargpool[i].drow_num = drow_num;
    cargpool[i].rmac = s;
    cargpool[i].ltnum = ltnum;
    cargpool[i].begin = i * chunk_size;
    cargpool[i].end = (i + 1) * chunk_size;

    if (threadpool_add(tpool, compact_drow, cargpool + i, 0))
    {
      EXIT_WITH_MSG("[!] failed to add worker to thread pool\n");
    }
  }

  cargpool[tpool->thread_count - 1].mac = mac;
  cargpool[tpool->thread_count - 1].drows = drows;
  cargpool[tpool->thread_count - 1].drow_num = drow_num;
  cargpool[tpool->thread_count - 1].rmac = s;
  cargpool[tpool->thread_count - 1].ltnum = ltnum;
  cargpool[tpool->thread_count - 1].begin =
      (tpool->thread_count - 1) * chunk_size;
  cargpool[tpool->thread_count - 1].end = drow_num + keq_num;

  if (threadpool_add(tpool, compact_drow, cargpool + (tpool->thread_count - 1),
                     0))
  {
    EXIT_WITH_MSG("[!] failed to add worker to thread pool\n");
  }

  if (threadpool_join(tpool, 0))
  {
    EXIT_WITH_MSG("[!] failed to join thread pool\n");
  }

  free(argpool);
  free(cargpool);
  free(afargpool);
}

/* function: mac_lzmap
 * usage: given the number of leading zeros of each row, compute the map from
 *      the number of leading zeros to the row index with that property. If no
 *      such row is found, UINT64_MAX will be filled instead. The domain is 0
 * ~ (n-1) arguments: 1) lzmap: container for the indices 2) n: the domain of
 * the map to compute, also the size of lzmap 3) clz: the indices of the first
 * non-zero entry of each row 4) eq_num: the number of eqs, also the size of
 * clz return: the number of values in the domain without a suitable row
 */
static inline void mac_lzmap(uint64_t *const __restrict__ lzmap,
                             const uint64_t n,
                             const uint64_t *const __restrict__ clz,
                             const uint64_t eq_num)
{
  memset(lzmap, 0xFF, n * sizeof(uint64_t));

  for (uint64_t i = 0; i < eq_num; ++i)
  {
    uint64_t lznum = clz[i];
    if (lznum < n)
    {
      lzmap[lznum] = i; // overwrite is fine
    }
  }
}

// weighted choice
typedef struct
{
  uint64_t index;
  uint32_t weight;
} EqWeight;

int compare_weight(const void *a, const void *b)
{
  uint32_t wa = ((EqWeight *)a)->weight;
  uint32_t wb = ((EqWeight *)b)->weight;
  if (wa < wb)
    return -1;
  if (wa > wb)
    return 1;
  return 0;
}

// Get weight of an equation
uint32_t get_equation_weight(Macaulay *mac, uint64_t eq_idx)
{
  MacRow *row = &mac->eqs[eq_idx];

  if (row->term_num == MAC_DROW || row->term_num == MAC_CROW)
  {
    uint32_t weight = 0;
    uint64_t num_words = (mac->term_num + 63) / 64;
    uint64_t *data = (row->term_num == MAC_DROW) ? row->row.d : row->row.c;

    for (uint64_t i = 0; i < num_words; ++i)
    {
      weight += __builtin_popcountll(data[i]);
    }
    return weight;
  }
  else
  {
    return row->term_num;
  }
}

/* function: mac_pvt
 * usage: perform pivoting on the permuted Macaulay matrix. The routine tries
 *      to move rows to its final position to form a diagonal line before row
 *      reduction. The rows which are not in their final position and the
 *      sub-system candidates are transformed into dense format and their
 * indices are stored in a container. The last keq_num of of the container are
 * the indices of sub-system candidates. arguments: 1) mac: pointer to
 * structure Macaulay 2) col_num: number of columns to perform Gaussian
 * elimination 3) keq_num: number equations to reduce below the last pivot 4)
 * clz: the indices of the first non-zero entry of each row 5) drows:
 * container for indices of the dense rows 6) mq_term_ratio: the ratio of
 * terms present in an eq in the original MQ system return: the number of
 * values in the domain without a suitable row
 */
uint64_t mac_pvt(Macaulay *__restrict__ mac, const uint64_t col_num,
                 const uint64_t keq_num, uint64_t *const __restrict__ clz,
                 uint32_t *const __restrict__ drows)
{

  uint64_t *lzmap = SMALLOC(uint64_t, col_num);
  uint64_t *crows = SMALLOC(uint64_t, col_num);
  mac_lzmap(lzmap, col_num, clz, mac->eq_num);

  uint64_t not_found = 0;
  uint64_t found = 0;
  for (uint64_t i = 0; i < col_num; ++i)
  {

    // find the perfect row
    uint64_t src_ridx = lzmap[i];
    if (UINT64_MAX == src_ridx)
    {
      drows[not_found++] = i;
      continue;
    }

    swap_rows(mac, i, src_ridx);

    // update lzmap and clz
    lzmap[i] = i;

    if (clz[i] < col_num)
    {
      lzmap[clz[i]] = src_ridx;
    }

    clz[src_ridx] = clz[i];
    clz[i] = i;
  }

  // randomly choose the equations to keep
  const uint64_t range = mac->eq_num - col_num;
  for (uint64_t i = 0; i < keq_num; ++i)
  {
    uint64_t idx = col_num + (rand() % range);
    swap_rows(mac, col_num + i, idx);
  }

  // transform the sub-system candidates into dense format
  for (uint64_t i = 0; i < keq_num; ++i)
  {
    drows[not_found + i] = col_num + i;
  }

  free(lzmap);
  return not_found;
}

/*
 */
void mac_pvt_transform(Macaulay *mac, const uint64_t col_num,
                       const uint64_t keq_num, const uint64_t not_found,
                       const uint32_t *const drows, const double mq_term_ratio)
{
  const uint64_t found = col_num - not_found;
  uint64_t *crows = SMALLOC(uint64_t, found);
  for (uint64_t i = 0, d = 0, c = 0; i < col_num; ++i)
  {
    if (d < not_found && drows[d] == i)
    {
      ++d;
      continue;
    }
    crows[c++] = i;
  }
  const uint64_t dr_slot_num = drow_slots_num(mac->term_num);
  mac->dmem_blk = (uint64_t *)calloc((not_found + keq_num) * dr_slot_num,
                                     sizeof(uint64_t));
  if (NULL == mac->dmem_blk)
  {
    EXIT_WITH_MSG("[!] insufficient memory. Trying to allocate %" PRIu64 " B of memery.\n", (not_found + keq_num) * dr_slot_num * sizeof(uint64_t));
  }

  // transform rows that are not in their final position into dense format
  for (uint64_t i = 0; i < not_found; ++i)
  {
    mac_to_drow(mac, drows[i], mac->dmem_blk + dr_slot_num * i);
  }
  // transform the sub-system candidates into dense format
  for (uint64_t i = 0; i < keq_num; ++i)
  {
    mac_to_drow(mac, col_num + i,
                mac->dmem_blk + dr_slot_num * (not_found + i));
  }
  // transform rows that are in their final position into compact format
  const uint64_t mq_tnum = binom(mac->var_num, 2) + mac->var_num + 1;
  const uint64_t cr_slot_num = crow_slot_num(mq_tnum, mq_term_ratio);
  mac->cmem_blk = (uint64_t *)malloc(mac_crow_memsize(mq_tnum, found, mq_term_ratio));
  if (NULL == mac->cmem_blk)
  {
    EXIT_WITH_MSG("[!] insufficient memory\n");
  }

  uint64_t *tmp = SMALLOC(uint64_t, dr_slot_num);
  for (uint64_t i = 0; i < found; ++i)
  {
    mac_to_crow(mac, crows[i], mac->cmem_blk + cr_slot_num * i,
                cr_slot_num, tmp, dr_slot_num);
  }

  free(tmp);
  free(crows);
}

/* Given the permuted columns of the set terms (unsorted, possibly with
 * duplicates from x^2 = x collisions), write the sorted, mod-2-cancelled row.
 */
static inline void row_from_cols(MacRow *const __restrict__ dst,
                                 uint32_t *const __restrict__ cols,
                                 const uint64_t cnt,
                                 bool *const __restrict__ flags)
{
  for (uint64_t i = 0; i < cnt; ++i)
  {
    flags[cols[i]] = !flags[cols[i]]; // x^2 = x collisions cancel mod 2
  }
  for (uint64_t i = 0; i < cnt; ++i)
  {
    const uint32_t d = cols[i];
    if (flags[d]) // first visit of a surviving column
    {
      dst->row.s[dst->term_num++] = d;
      flags[d] = false;
    }
  }
}

/* usage: build (multiplier * equation) as a sparse row, O(nnz), ascending.
 * cols is scratch with room for mq_term_num entries. dst->row.s must have room
 * for the equation's number of non-zero terms (cancellation only shrinks it).
 */
static inline void
muleq_perm_row(MacRow *const __restrict__ dst,
               const bool *const __restrict__ src, const uint64_t mq_term_num,
               const uint64_t mac_term_num,
               const uint64_t *const __restrict__ indices,
               const uint64_t *const __restrict__ idx_map,
               uint32_t *const __restrict__ cols,
               bool *const __restrict__ flags)
{
  uint64_t cnt = 0;
  for (uint64_t i = 0; i < mq_term_num; ++i)
  {
    if (!src[mq_term_num - 1 - i])
    {
      continue;
    }
    cols[cnt++] = (uint32_t)idx_map[indices[mac_term_num - 1 - i]];
  }
  row_from_cols(dst, cols, cnt, flags);
}

/* usage: same for an original (square free) equation, multiplier 1 */
static inline void
cpy_eq_perm_row(MacRow *const __restrict__ dst,
                const bool *const __restrict__ src,
                const uint64_t mq_term_num, const uint64_t mac_term_num,
                const uint64_t *const __restrict__ idx_map,
                uint32_t *const __restrict__ cols,
                bool *const __restrict__ flags)
{
  uint64_t cnt = 0;
  for (uint64_t i = 0; i < mq_term_num; ++i)
  {
    if (!src[mq_term_num - 1 - i])
    {
      continue;
    }
    cols[cnt++] = (uint32_t)idx_map[mac_term_num - 1 - i];
  }
  row_from_cols(dst, cols, cnt, flags);
}

/* function: mac_build_rows
 * usage: phase 3. After mac_pvt, build the sparse rows that are still needed:
 *      the rows at positions [0, col_num + keq_num). Every other row is never
 *      built. Same loop nest and row numbering as mac_init_perm, so row_id is
 *      the dest_eq_idx of mac_init_perm.
 * arguments: the ones of mac_init_perm, plus
 *      7) clz: the positional clz as left by mac_pvt (debug check only)
 *      8) col_num, 9) keq_num: as given to mac_pvt
 * result: mac->mem_blk holds the kept rows; mac->eqs[p].row.s / term_num are set
 *      for every position p < col_num + keq_num
 */
void mac_build_rows(Macaulay *mac, const bool *mqsys, const uint64_t eq_num,
                    const uint64_t var_num, const uint64_t term_num,
                    const uint64_t *const __restrict__ idx_map,
                    const uint64_t *const __restrict__ clz,
                    const uint64_t col_num, const uint64_t keq_num)
{
  assert(var_num == mac->var_num);
  assert(eq_num == mac->mq_eq_num);
  assert(mac->term_num <= UINT32_MAX); // row.s holds uint32_t columns
  const uint64_t build_num = col_num + keq_num;
  assert(build_num <= mac->eq_num);

  const uint64_t deg_eq = mac->mq_deg_eq;

  // 1. which row ids are kept, and at which position they sit
  uint64_t *pos_of_id = SMALLOC(uint64_t, mac->eq_num);
  memset(pos_of_id, 0xFF, mac->eq_num * sizeof(uint64_t)); // UINT64_MAX = not kept
  for (uint64_t p = 0; p < build_num; ++p)
  {
    pos_of_id[mac->eqs[p].row_id] = p;
  }

  // 2. a row's size is at most the number of non-zero terms of its MQ equation
  //    (cancellation only removes terms); row_id % eq_num is its equation
  uint32_t *nzc = SMALLOC(uint32_t, eq_num);
  for (uint64_t e = 0; e < eq_num; ++e)
  {
    uint32_t c = 0;
    for (uint64_t j = 0; j < term_num; ++j)
    {
      c += mqsys[e * term_num + j];
    }
    nzc[e] = c;
  }

  uint64_t total = 0;
  for (uint64_t p = 0; p < build_num; ++p)
  {
    total += nzc[mac->eqs[p].row_id % eq_num];
  }
  mac->mem_blk = SMALLOC(uint32_t, total ? total : 1);

  uint64_t cursor = 0;
  for (uint64_t p = 0; p < build_num; ++p)
  {
    mac->eqs[p].row.s = mac->mem_blk + cursor;
    mac->eqs[p].term_num = 0;
    cursor += nzc[mac->eqs[p].row_id % eq_num];
  }
  free(nzc);

  // 3. same loop nest as mac_init_perm; skip a whole multiplier block, including
  //    cmp_indices, when none of its rows is kept
  bool *flags = SMALLOC(bool, mac->term_num);
  memset(flags, 0x0, mac->term_num * sizeof(bool));
  uint32_t *cols = SMALLOC(uint32_t, term_num);
  uint64_t *indices = SMALLOC(uint64_t, mac->term_num);
  uint64_t *combinations = SMALLOC(uint64_t, mac->deg);
  uint64_t dest_eq_idx = 0;

  for (int64_t k = (int64_t)mac->deg - deg_eq; k >= 1; --k)
  {
    if ((uint64_t)k > var_num)
    {
      continue;
    }

    first_combination(combinations, (uint64_t)k);

    do
    {
      bool needed = false;
      for (uint64_t e = 0; e < eq_num && !needed; ++e)
      {
        needed = (UINT64_MAX != pos_of_id[dest_eq_idx + e]);
      }

      if (needed)
      {
        cmp_indices(indices, mac->var_num, mac->deg, deg_eq,
                    combinations, (uint64_t)k, term_num, mac->term_num);
        for (uint64_t e = 0; e < eq_num; ++e)
        {
          const uint64_t p = pos_of_id[dest_eq_idx + e];
          if (UINT64_MAX == p)
          {
            continue;
          }
          muleq_perm_row(mac->eqs + p, mqsys + term_num * e, term_num,
                         mac->term_num, indices, idx_map, cols, flags);
        }
      }
      dest_eq_idx += eq_num;
    } while (next_comb(combinations, (uint64_t)k, var_num));
  }
  for (uint64_t e = 0; e < eq_num; ++e)
  {
    const uint64_t p = pos_of_id[dest_eq_idx];
    if (UINT64_MAX != p)
    {
      cpy_eq_perm_row(mac->eqs + p, mqsys + term_num * e, term_num,
                      mac->term_num, idx_map, cols, flags);
    }
    ++dest_eq_idx;
  }
  assert(dest_eq_idx == mac->eq_num);
  free(combinations);
  free(indices);
  free(flags);
  free(cols);
  free(pos_of_id);
}

/* function: mono_idx
 * usage: given the degree and the variables in a monomial, computes its index
 *      according to grlex order.
 * arguments:
 *      1) deg: degree of the Macaulay matrix
 *      2) var_num: number of variables in the system
 *      3) vars: a sorted array of integers representing the monomial,
 *              e.g. for x1x3x4, one must pass [0, 2, 3]
 *      4) mvar_num: number of variables in the monomial
 * return: the index
 */
inline uint64_t mono_idx(const uint64_t deg, const uint64_t var_num,
                         const uint64_t *vars, const uint64_t mvar_num)
{
  assert(mvar_num <= var_num);
  assert(mvar_num <= deg);

  uint64_t idx = 0;

  for (uint64_t k = mvar_num + 1; k <= deg; ++k)
  {
    idx += binom(var_num, k);
  }

  for (uint64_t j = 0; j < mvar_num; ++j)
  {
    idx += binom(vars[j], j + 1);
  }

  return idx;
}

/* function: fmono_idx
 * usage: given the degree and the multiplier xi (and possibly xj), computes
 * the index for the first monomials of the product xi (* xj) * eq. If we
 *      organize the rows as block of equation which are multiplied by the
 * same multipliers, these indices form a boundary in the Macaulay matrix
 * where all entries below the equation block in the same column and before in
 * the same row must be zero. arguments: 1) deg: degree of the Macaulay matrix
 *      2) var_num: number of variables
 *      3) vas: an sorted array of integers representing the multipliers, e.g
 *              for x1, x5, one must pass [0, 4]
 *      4) mvar_num: number of multipliers, can be 1 or 2
 * return: the index aforementioned
 */
inline uint64_t fmono_idx(const uint64_t deg, const uint64_t deg_eq, const uint64_t var_num,
                          const uint64_t *const vars, const uint64_t mvar_num)
{
  assert(1 <= mvar_num || deg - deg_eq >= mvar_num);

  // uint64_t indices[4]; // at most degree 4
  // indices[0] = 0;      // x1
  // indices[1] = 1;      // x2
  // indices[2] = 2;      // x3
  // indices[3] = 3;      // x4
  // uint64_t mdeg = 3;

  // // the smaller multiplier
  // if (2 < vars[0])
  // { // not x1 ~ x3
  //   indices[2] = vars[0];
  // }

  // // the larger multiplier
  // if (2 == mvar_num)
  // {
  //   if (3 < vars[1])
  //   { // not x1 ~ x4
  //     indices[3] = vars[1];
  //   }
  //   ++mdeg;
  // }

  uint64_t indices[deg];
  for (uint64_t i = 0; i < deg_eq; ++i)
    indices[i] = i;

  uint64_t mdeg = deg_eq;
  for (uint64_t t = 0; t < mvar_num; ++t)
  {
    const uint64_t p = deg_eq + t; // default placeholder position/value
    indices[p] = (vars[t] > p) ? vars[t] : p;
    ++mdeg;
  }

  return mono_idx(deg, var_num, indices, mdeg);
}

/* subroutine of mac_vbound */
// TODO: optimize this
static inline void idx2vars(uint64_t *const vars, const uint64_t idx)
{
  uint64_t i = 1;
  uint64_t offset = 0;

  while ((offset + i) < idx)
  {
    offset += i;
    ++i;
  }

  vars[1] = i;
  vars[0] = idx - offset;
}

/* function: mac_vbound
 * usage: given the index of a row in the Macaulay matrix, return the index of
 *      the first monomial that might be nonzero
 * arguments:
 *      1) eq_num: number of equations in the original MQ system
 *      2) var_num: number of variables in the original MQ system
 *      3) deg: degree of the Macaulay matrix
 *      4) idx: index of the row
 * return: index of the column representing the monomial
 */
inline uint64_t mac_vbound(const uint64_t eq_num, const uint64_t var_num,
                           const uint64_t deg, const uint64_t deg_eq, const uint64_t idx)
{
  uint64_t vars[4];
  uint64_t eqgrp_idx = idx / eq_num;

  if (3 == deg)
  {
    if (eqgrp_idx < var_num)
    {
      vars[0] = eqgrp_idx;
      return fmono_idx(3, 2, var_num, vars, 1);
    }

    // original MQ system
    vars[0] = 0;
    vars[1] = 1;
    return mono_idx(3, var_num, vars, 2); // x1x2
  }

  const uint64_t d2_sep = binom(var_num, 2);
  const uint64_t d1_sep = d2_sep + var_num;

  if (eqgrp_idx < d2_sep)
  {

    // xixj * MQ system
    idx2vars(vars, eqgrp_idx);
    return fmono_idx(4, 2, var_num, vars, 2);
  }
  else if (eqgrp_idx < d1_sep)
  {

    // xi * MQ system
    vars[0] = eqgrp_idx - d2_sep;
    return fmono_idx(4, 2, var_num, vars, 1);
  }
  else if (eqgrp_idx == d1_sep)
  {

    // original MQ system
    vars[0] = 0;
    vars[1] = 1;
    return mono_idx(4, var_num, vars, 2); // x1x2
  }
  else
  {
    return -1; // sth wrong, let it explode
  }
}

/* function: mac_hsnum
 * usage: compute the number of column where the horizontal boundary changes
 * arguments:
 *      1) var_num: number of variables
 *      2) deg: degree of the Macaulay matrix
 * return: the number
 */
inline uint64_t mac_hsnum(const uint64_t var_num, const uint64_t deg)
{
  uint64_t num = var_num - 1;

  if (4 == deg)
  {
    num += binom(var_num - 2, 2);
  }

  return num;
}

/* function: mac_hseps
 * usage: compute the column indices where the horizontal boundary changes
 *      and the horizontal boundary
 * arguments:
 *      1) ses: storage for the indices of horizonal separators
 *      2) hbs: storge for the horizonal boundary
 *      3) eq_num: number of eqs in the original MQ system
 *      4) var_num: number of variables in the original MQ system
 *      5) deg: degree of the Macaulay matrix
 * return: void
 */
void mac_hseps(uint64_t *const __restrict__ ses,
               uint64_t *const __restrict__ hbs, const uint64_t eq_num,
               const uint64_t var_num, const uint64_t deg)
{
  uint64_t pass = 0;
  uint64_t vars[4];

  if (4 == deg)
  {
    ses[pass] = 0;            // x1x2x3x4
    hbs[pass++] = 6 * eq_num; // choose(4, 2)

    for (uint64_t i = 4; i < var_num; ++i)
    {
      vars[0] = 0;
      vars[1] = 1;
      vars[2] = 2;
      vars[3] = i;
      ses[pass] = mono_idx(4, var_num, vars, 4); // x1x2x3x?
      hbs[pass] = hbs[pass - 1] + 3 * eq_num;
      ++pass;

      for (uint64_t j = 3; j < i; ++j)
      {
        vars[2] = j;
        ses[pass] = mono_idx(4, var_num, vars, 4); // x1x2x?x?
        hbs[pass] = hbs[pass - 1] + eq_num;
        ++pass;
      }
    }
  }

  vars[0] = 0;
  vars[1] = 1;
  vars[2] = 2;
  ses[pass] = mono_idx(deg, var_num, vars, 3); // x1x2x3
  hbs[pass] = 3 * eq_num + ((3 == deg) ? 0 : hbs[pass - 1]);
  ++pass;

  for (uint64_t i = 3; i < var_num; ++i)
  {
    vars[2] = i;
    ses[pass] = mono_idx(deg, var_num, vars, 3); // x1x2x?
    hbs[pass] = hbs[pass - 1] + eq_num;
    ++pass;
  }

  ses[pass] = mono_idx(deg, var_num, vars, 2); // x1x2
  hbs[pass] = hbs[pass - 1] + eq_num;
}

/* function: mac_hbound
 * usage: given the index of a column in the Macaulay matrix, return the index
 * of the last equation whose monomial corresponding to that index can be
 *      nonzero.
 * arguments:
 *      1) idx: index of the column
 *      2) senum: size of seps
 *      3) ses: precomputed indices where the horizontal bound changes
 *      4) hbs: horizontal bounds
 * return: the index of the row representing the equation
 */
uint64_t mac_hbound(const uint64_t idx, const uint64_t senum,
                    const uint64_t *const __restrict__ ses,
                    const uint64_t *const __restrict__ hbs)
{
  // TODO: use binary search
  if (senum <= 16)
  {
    uint64_t i = 0;
    while (i < senum && ses[i] < idx)
    {
      ++i;
    }
    return i;
  }
  else
  {
    uint64_t left = 0;
    uint64_t right = senum;

    printf("\t\t senum value: %" PRIu64 "\n", senum);

    while (left < right)
    {
      uint64_t mid = left + (right - left) / 2;

      if (ses[mid] < idx)
      {
        left = mid + 1;
      }
      else
      {
        right = mid;
      }
    }
    return hbs[left];
  }
}
