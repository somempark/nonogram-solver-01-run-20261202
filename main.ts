// Nonogram solver — written fresh for make.fun nonogram-solver-01-run-20261202.
// Approach: exact line solving by prefix/suffix DP over block placements,
// iterated to a fixed point, then probing at the root and depth-first search
// with propagation at every node. Fully deterministic: work is bounded by
// node counts, never by the wall clock, so two runs on the same set write
// identical bytes.
//
// Usage (harness): node /bot/main.ts reads /input/<id>/puzzle.txt and writes
// /output/<id>/solution.txt. Locally the same paths can be overridden with
// MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Scratch buffers reused by every line solve (single-threaded, no
// allocation in the hot loop). Sized for lines up to 128 cells / 64 blocks.
const SCR = {
  fillOk: new Int32Array(129),
  pref: new Uint8Array(129 * 65),
  suf: new Uint8Array(129 * 65),
  possible: new Uint8Array(128),
  diff: new Int16Array(129),
  prefC: new Float64Array(129 * 65),
  sufC: new Float64Array(129 * 65),
  fillC: new Float64Array(128),
  emptyC: new Float64Array(128),
  diffF: new Float64Array(129),
  logF: new Float64Array(129 * 65),
  logB: new Float64Array(129 * 65),
  logA: new Float64Array(129),
  logG: new Float64Array(129),
  logPref: new Float64Array(130),
  logWF: new Float64Array(129),
  logWE: new Float64Array(129),
  badPref: new Int32Array(130),
  logFill: new Float64Array(129),
  logEmpty: new Float64Array(129),
};
const CAP = 1e9;

// ---------------------------------------------------------------------------
// Line solving
//
// solveLine(clue, known) returns, for every cell of the line, a bitmask of the
// values some placement consistent with `known` can take (1 = empty possible,
// 2 = filled possible), or null when no placement is consistent at all.
// Computed with two DP tables (prefix / suffix feasibility) plus a difference
// array over the placements, so it costs O(n * blocks) and never enumerates
// the (possibly huge) placement list.
// ---------------------------------------------------------------------------
function solveLine(clue: number[], known: Int8Array): Uint8Array | null {
  const n = known.length;
  const m = clue.length;
  const W = m + 1;
  const { fillOk, pref, suf, possible, diff } = SCR;
  const at = (i: number, k: number): number => i * W + k;

  for (let i = 0; i < n; i++) fillOk[i + 1] = fillOk[i] + (known[i] !== EMPTY ? 1 : 0);
  const rangeFillable = (a: number, b: number): boolean =>
    fillOk[b] - fillOk[a] === b - a;

  // pref[i][k]: first k blocks fit in the first i cells, cells after the last
  // block (up to i - 1) empty.
  pref.fill(0, 0, (n + 1) * W);
  pref[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    pref[at(i, 0)] = pref[at(i - 1, 0)] && known[i - 1] !== FILLED ? 1 : 0;
  }
  for (let k = 1; k <= m; k++) {
    const L = clue[k - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== FILLED && pref[at(i - 1, k)]) v = 1;
      if (i >= L && rangeFillable(i - L, i)) {
        if (i - L === 0) {
          if (k === 1) v = 1;
        } else if (known[i - L - 1] !== FILLED && pref[at(i - L - 1, k - 1)]) {
          v = 1;
        }
      }
      pref[at(i, k)] = v;
    }
  }
  if (!pref[at(n, m)]) return null;

  // suf[i][k]: blocks k..m-1 fit in cells [i, n), cells before the first block
  // (from i on) empty.
  suf.fill(0, 0, (n + 1) * W);
  suf[at(n, m)] = 1;
  for (let k = m; k >= 0; k--) {
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (k === m) {
        v = known[i] !== FILLED && suf[at(i + 1, m)] ? 1 : 0;
      } else {
        if (known[i] !== FILLED && suf[at(i + 1, k)]) v = 1;
        const L = clue[k]!;
        if (i + L <= n && rangeFillable(i, i + L)) {
          if (i + L === n) {
            if (k === m - 1) v = 1;
          } else if (known[i + L] !== FILLED && suf[at(i + L + 1, k + 1)]) {
            v = 1;
          }
        }
      }
      suf[at(i, k)] = v;
    }
  }

  for (let j = 0; j < n; j++) {
    if (known[j] === FILLED) {
      possible[j] = 2;
      continue;
    }
    if (known[j] === EMPTY) {
      possible[j] = 1;
      continue;
    }
    let canEmpty = 0;
    for (let k = 0; k <= m; k++) {
      if (pref[at(j, k)] && suf[at(j + 1, k)]) {
        canEmpty = 1;
        break;
      }
    }
    possible[j] = canEmpty ? 1 : 0;
  }
  // Cells some placement fills: sweep every feasible (block, start) pair and
  // mark its span with a difference array.
  diff.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const L = clue[k]!;
    for (let s = 0; s + L <= n; s++) {
      // Left: first k blocks fit before s with cell s-1 empty as separator
      // (for k = 0 the first s cells must all be empty).
      if (k === 0) {
        if (!pref[at(s, 0)]) continue;
      } else {
        if (s < 1 || known[s - 1] === FILLED || !pref[at(s - 1, k)]) continue;
      }
      if (!rangeFillable(s, s + L)) continue;
      const after = s + L;
      if (after === n) {
        if (k !== m - 1) continue;
      } else if (known[after] === FILLED) {
        continue;
      } else if (!suf[at(after + 1, k + 1)]) {
        continue;
      }
      diff[s]++;
      diff[s + L]--;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j];
    if (run > 0) possible[j] |= 2;
  }
  for (let j = 0; j < n; j++) {
    if (possible[j] === 0) return null;
  }
  return possible;
}

// Count, per cell, how many placements of the line fill it vs leave it
// empty (counts capped at CAP), written into outFill / outEmpty. Returns
// the total number of placements, or null when the line is infeasible.
// Used only to order branches and to build marginals.
function countLine(
  clue: number[],
  known: Int8Array,
  outFill: Float64Array,
  outEmpty: Float64Array,
): number | null {
  const n = known.length;
  const m = clue.length;
  const W = m + 1;
  const { fillOk, prefC, sufC } = SCR;
  const fillC = outFill;
  const emptyC = outEmpty;
  const at = (i: number, k: number): number => i * W + k;
  for (let i = 0; i < n; i++) fillOk[i + 1] = fillOk[i] + (known[i] !== EMPTY ? 1 : 0);
  const rangeFillable = (a: number, b: number): boolean =>
    fillOk[b] - fillOk[a] === b - a;
  const add = (a: number, b: number): number => {
    const s = a + b;
    return s > CAP ? CAP : s;
  };

  prefC.fill(0, 0, (n + 1) * W);
  prefC[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    prefC[at(i, 0)] = known[i - 1] !== FILLED ? prefC[at(i - 1, 0)] : 0;
  }
  for (let k = 1; k <= m; k++) {
    const L = clue[k - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (known[i - 1] !== FILLED) v = add(v, prefC[at(i - 1, k)]);
      if (i >= L && rangeFillable(i - L, i)) {
        if (i - L === 0) {
          if (k === 1) v = add(v, 1);
        } else if (known[i - L - 1] !== FILLED) {
          v = add(v, prefC[at(i - L - 1, k - 1)]);
        }
      }
      prefC[at(i, k)] = v;
    }
  }
  const total = prefC[at(n, m)];
  if (total === 0) return null;

  sufC.fill(0, 0, (n + 1) * W);
  sufC[at(n, m)] = 1;
  for (let k = m; k >= 0; k--) {
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (k === m) {
        v = known[i] !== FILLED ? sufC[at(i + 1, m)] : 0;
      } else {
        if (known[i] !== FILLED) v = add(v, sufC[at(i + 1, k)]);
        const L = clue[k]!;
        if (i + L <= n && rangeFillable(i, i + L)) {
          if (i + L === n) {
            if (k === m - 1) v = add(v, 1);
          } else if (known[i + L] !== FILLED) {
            v = add(v, sufC[at(i + L + 1, k + 1)]);
          }
        }
      }
      sufC[at(i, k)] = v;
    }
  }

  fillC.fill(0, 0, n);
  emptyC.fill(0, 0, n);
  for (let j = 0; j < n; j++) {
    let e = 0;
    for (let k = 0; k <= m; k++) {
      const a = prefC[at(j, k)];
      if (a) e = add(e, Math.min(CAP, a * sufC[at(j + 1, k)]));
    }
    emptyC[j] = Math.min(CAP, e);
  }
  const diff = SCR.diffF;
  diff.fill(0, 0, n + 1);
  for (let k = 0; k < m; k++) {
    const L = clue[k]!;
    for (let s = 0; s + L <= n; s++) {
      // Left: first k blocks fit before s with cell s-1 empty as separator
      // (for k = 0 the first s cells must all be empty).
      let a = 0;
      if (k === 0) {
        a = prefC[at(s, 0)];
      } else if (s >= 1 && known[s - 1] !== FILLED) {
        a = prefC[at(s - 1, k)];
      }
      if (!a) continue;
      if (!rangeFillable(s, s + L)) continue;
      const after = s + L;
      let b = 0;
      if (after === n) {
        if (k !== m - 1) continue;
        b = 1;
      } else if (known[after] === FILLED) {
        continue;
      } else {
        b = sufC[at(after + 1, k + 1)];
      }
      if (!b) continue;
      const ways = Math.min(CAP, a * b);
      // Add `ways` to every cell of [s, s+L): difference array of counts.
      // Counts are floats here, so use a second diff pass via fillC directly
      // would be O(n*L); instead accumulate with the diff array as numbers.
      diff[s] += ways;
      diff[s + L] -= ways;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += diff[j];
    fillC[j] = Math.min(CAP, run);
  }
  return total;
}

const NEG_INF = -1e100;
function ladd(a: number, b: number): number {
  if (a <= NEG_INF / 2) return b;
  if (b <= NEG_INF / 2) return a;
  // exp(-40) is far below one float64 ulp, so the smaller term vanishes.
  if (a - b > 40) return a;
  if (b - a > 40) return b;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

// Weighted line marginals: the probability each cell of the line is filled,
// over the line's placements weighted by wFill / wEmpty (the other factor's
// beliefs). Forward-backward DP in log space. Writes probabilities into
// outP; returns false when no placement fits the known cells.
function weightedLineMarginals(
  clue: number[],
  known: Int8Array,
  wFill: Float64Array,
  wEmpty: Float64Array,
  outP: Float64Array,
): boolean {
  const n = known.length;
  const m = clue.length;
  const W = m + 1;
  const { logF, logB, logA, logG, logPref, logWF, logWE, badPref, logFill, logEmpty } = SCR;
  const at = (i: number, k: number): number => i * W + k;
  // Per-cell log weights, computed once (they were recomputed per DP
  // state), and a prefix count of cells that cannot be filled, so a block
  // placement test is O(1) instead of O(block length).
  logA[0] = 0;
  badPref[0] = 0;
  for (let i = 0; i < n; i++) {
    logWF[i] = Math.log(wFill[i]! > 0 ? wFill[i]! : 1e-300);
    logWE[i] = Math.log(wEmpty[i]! > 0 ? wEmpty[i]! : 1e-300);
    logA[i + 1] = logA[i]! + logWF[i]!;
    badPref[i + 1] = badPref[i]! + (known[i] === EMPTY ? 1 : 0);
  }
  const canEmpty = (i: number): boolean => known[i] !== FILLED;
  const fillable = (a: number, b: number): boolean =>
    badPref[b]! - badPref[a]! === 0;
  const blockLogWeight = (a: number, b: number): number =>
    logA[b]! - logA[a]!;

  // Forward: logF[i][k] = log weight of partial placements of the first k
  // blocks in cells [0, i), all cells assigned, trailing cells empty.
  for (let i = 0; i <= n; i++)
    for (let k = 0; k <= m; k++) logF[at(i, k)] = NEG_INF;
  logF[at(0, 0)] = 0;
  for (let i = 1; i <= n; i++) {
    logF[at(i, 0)] = canEmpty(i - 1)
      ? logF[at(i - 1, 0)] + logWE[i - 1]!
      : NEG_INF;
  }
  for (let k = 1; k <= m; k++) {
    const L = clue[k - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = NEG_INF;
      if (canEmpty(i - 1)) v = ladd(v, logF[at(i - 1, k)] + logWE[i - 1]!);
      if (i >= L && fillable(i - L, i)) {
        if (i - L === 0) {
          if (k === 1) v = ladd(v, blockLogWeight(0, L));
        } else if (canEmpty(i - L - 1)) {
          v = ladd(
            v,
            logF[at(i - L - 1, k - 1)] +
              logWE[i - L - 1]! +
              blockLogWeight(i - L, i),
          );
        }
      }
      logF[at(i, k)] = v;
    }
  }
  const logZ = logF[at(n, m)];
  if (logZ <= NEG_INF / 2) return false;

  // Backward: logB[i][k] = log weight of placements of blocks k..m-1 in
  // cells [i, n).
  for (let i = 0; i <= n; i++)
    for (let k = 0; k <= m; k++) logB[at(i, k)] = NEG_INF;
  logB[at(n, m)] = 0;
  for (let k = m; k >= 0; k--) {
    for (let i = n - 1; i >= 0; i--) {
      let v = NEG_INF;
      if (k === m) {
        v = canEmpty(i) ? logB[at(i + 1, m)] + logWE[i]! : NEG_INF;
      } else {
        if (canEmpty(i)) v = ladd(v, logB[at(i + 1, k)] + logWE[i]!);
        const L = clue[k]!;
        if (i + L <= n && fillable(i, i + L)) {
          if (i + L === n) {
            if (k === m - 1) v = ladd(v, blockLogWeight(i, i + L));
          } else if (canEmpty(i + L)) {
            v = ladd(
              v,
              blockLogWeight(i, i + L) +
                logWE[i + L]! +
                logB[at(i + L + 1, k + 1)],
            );
          }
        }
      }
      logB[at(i, k)] = v;
    }
  }

  // Per-cell log marginals, all cells in one pass.
  for (let j = 0; j < n; j++) {
    logFill[j] = NEG_INF;
    logEmpty[j] = NEG_INF;
  }
  for (let j = 0; j < n; j++) {
    // Empty: first k blocks in [0, j), cell j empty, blocks k.. in [j+1, n).
    if (canEmpty(j)) {
      for (let k = 0; k <= m; k++) {
        const a = logF[at(j, k)];
        const b = logB[at(j + 1, k)];
        if (a > NEG_INF / 2 && b > NEG_INF / 2) {
          logEmpty[j] = ladd(logEmpty[j]!, a + logWE[j]! + b);
        }
      }
    }
  }
  for (let k = 0; k < m; k++) {
    const L = clue[k]!;
    const nStarts = n - L + 1;
    let maxG = NEG_INF;
    for (let s = 0; s < nStarts; s++) {
      let g = NEG_INF;
      if (fillable(s, s + L)) {
        const left =
          s === 0
            ? k === 0
              ? 0
              : NEG_INF
            : canEmpty(s - 1)
              ? logF[at(s - 1, k)] + logWE[s - 1]!
              : NEG_INF;
        const after = s + L;
        const right =
          after === n
            ? k === m - 1
              ? 0
              : NEG_INF
            : canEmpty(after)
              ? logWE[after]! + logB[at(after + 1, k + 1)]
              : NEG_INF;
        if (left > NEG_INF / 2 && right > NEG_INF / 2) {
          g = left + blockLogWeight(s, s + L) + right;
        }
      }
      logG[s] = g;
      if (g > maxG) maxG = g;
    }
    if (maxG <= NEG_INF / 2) continue;
    // Sliding window: cell j is covered by starts s in [j-L+1, j].
    logPref[0] = 0;
    for (let s = 0; s < nStarts; s++) {
      const g = logG[s]!;
      logPref[s + 1] = logPref[s]! + (g > NEG_INF / 2 ? Math.exp(g - maxG) : 0);
    }
    for (let j = 0; j < n; j++) {
      const lo = j - L + 1 < 0 ? 0 : j - L + 1;
      const hi = j < nStarts - 1 ? j : nStarts - 1;
      if (lo > hi) continue;
      const wsum = logPref[hi + 1]! - logPref[lo]!;
      if (wsum <= 0) continue;
      logFill[j] = ladd(logFill[j]!, maxG + Math.log(wsum));
    }
  }
  for (let j = 0; j < n; j++) {
    const lf = logFill[j]!;
    const le = logEmpty[j]!;
    if (lf <= NEG_INF / 2 && le <= NEG_INF / 2) return false;
    const d = le - lf;
    outP[j] = d > 700 ? 0 : d < -700 ? 1 : 1 / (1 + Math.exp(d));
  }
  return true;
}


// ---------------------------------------------------------------------------
// Puzzle state + propagation
// ---------------------------------------------------------------------------
class Puzzle {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // UNKNOWN / EMPTY / FILLED, row-major
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowMask: Uint8Array; // last line-solve mask per row (H * W)
  colMask: Uint8Array; // last line-solve mask per column (W * H)
  rowQ: Int32Array;
  colQ: Int32Array;
  rowInQ: Uint8Array;
  colInQ: Uint8Array;
  margP: Float64Array; // combined row+column marginal per cell, recomputed
  tmpF: Float64Array;
  tmpE: Float64Array;
  belief: Float64Array; // belief-propagation belief per cell
  rowBel: Float64Array; // row factor's belief per cell
  colBel: Float64Array; // column factor's belief per cell
  wF: Float64Array; // scratch weights (length 128)
  wE: Float64Array;
  tmpP: Float64Array; // scratch probabilities (length 128)

  constructor(W: number, H: number, rows: number[][], cols: number[][]) {
    this.W = W;
    this.H = H;
    this.rows = rows;
    this.cols = cols;
    this.grid = new Int8Array(W * H).fill(UNKNOWN);
    this.rowBuf = new Int8Array(W);
    this.colBuf = new Int8Array(H);
    this.rowMask = new Uint8Array(H * W).fill(3);
    this.colMask = new Uint8Array(W * H).fill(3);
    this.rowQ = new Int32Array(W * H + H);
    this.colQ = new Int32Array(W * H + W);
    this.rowInQ = new Uint8Array(H);
    this.colInQ = new Uint8Array(W);
    this.margP = new Float64Array(W * H).fill(0.5);
    this.tmpF = new Float64Array(128);
    this.tmpE = new Float64Array(128);
    this.belief = new Float64Array(W * H).fill(0.5);
    this.rowBel = new Float64Array(W * H).fill(0.5);
    this.colBel = new Float64Array(W * H).fill(0.5);
    this.wF = new Float64Array(128);
    this.wE = new Float64Array(128);
    this.tmpP = new Float64Array(128);
  }

  clone(): Puzzle {
    const p = new Puzzle(this.W, this.H, this.rows, this.cols);
    p.grid.set(this.grid);
    p.rowMask.set(this.rowMask);
    p.colMask.set(this.colMask);
    p.belief.set(this.belief);
    p.rowBel.set(this.rowBel);
    p.colBel.set(this.colBel);
    p.margP.set(this.margP);
    return p;
  }

  // Propagate line solving to a fixed point, starting from the given seed
  // lines (null = every line). Returns false on contradiction.
  propagate(
    seedRows: number[] | null,
    seedCols: number[] | null,
  ): boolean {
    const { W, H, grid } = this;
    let rqHead = 0;
    let rqTail = 0;
    let cqHead = 0;
    let cqTail = 0;
    this.rowInQ.fill(0);
    this.colInQ.fill(0);
    const enqueueRow = (y: number): void => {
      if (!this.rowInQ[y]) {
        this.rowInQ[y] = 1;
        this.rowQ[rqTail++] = y;
      }
    };
    const enqueueCol = (x: number): void => {
      if (!this.colInQ[x]) {
        this.colInQ[x] = 1;
        this.colQ[cqTail++] = x;
      }
    };
    if (seedRows === null && seedCols === null) {
      for (let y = 0; y < H; y++) enqueueRow(y);
      for (let x = 0; x < W; x++) enqueueCol(x);
    } else {
      if (seedRows !== null) for (const y of seedRows) enqueueRow(y);
      if (seedCols !== null) for (const x of seedCols) enqueueCol(x);
    }
    while (rqHead < rqTail || cqHead < cqTail) {
      while (rqHead < rqTail) {
        const y = this.rowQ[rqHead++]!;
        this.rowInQ[y] = 0;
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
        const possible = solveLine(this.rows[y]!, this.rowBuf);
        if (possible === null) return false;
        this.rowMask.set(possible.subarray(0, W), y * W);
        for (let x = 0; x < W; x++) {
          const mask = possible[x]!;
          if (mask === 3) continue;
          const v = mask === 1 ? EMPTY : FILLED;
          const pos = y * W + x;
          if (grid[pos] === UNKNOWN) {
            grid[pos] = v;
            enqueueCol(x);
          } else if (grid[pos] !== v) {
            return false;
          }
        }
      }
      while (cqHead < cqTail) {
        const x = this.colQ[cqHead++]!;
        this.colInQ[x] = 0;
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
        const possible = solveLine(this.cols[x]!, this.colBuf);
        if (possible === null) return false;
        this.colMask.set(possible.subarray(0, H), x * H);
        for (let y = 0; y < H; y++) {
          const mask = possible[y]!;
          if (mask === 3) continue;
          const v = mask === 1 ? EMPTY : FILLED;
          const pos = y * W + x;
          if (grid[pos] === UNKNOWN) {
            grid[pos] = v;
            enqueueRow(y);
          } else if (grid[pos] !== v) {
            return false;
          }
        }
      }
    }
    return true;
  }

  unknownCount(): number {
    let c = 0;
    for (let i = 0; i < this.grid.length; i++) if (this.grid[i] === UNKNOWN) c++;
    return c;
  }

  // Combined marginals: for every line, the exact per-cell fill fraction
  // over its placements (from the counting DP); a cell's marginal is the
  // average of its row's and its column's. Returns false on contradiction.
  computeMarginals(): boolean {
    const { W, H, grid } = this;
    this.margP.fill(0);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x]!;
      const total = countLine(this.rows[y]!, this.rowBuf, this.tmpF, this.tmpE);
      if (total === null) return false;
      for (let x = 0; x < W; x++) {
        const f = this.tmpF[x]!;
        const e = this.tmpE[x]!;
        this.margP[y * W + x] = f / (f + e) / 2;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
      const total = countLine(this.cols[x]!, this.colBuf, this.tmpF, this.tmpE);
      if (total === null) return false;
      for (let y = 0; y < H; y++) {
        const f = this.tmpF[y]!;
        const e = this.tmpE[y]!;
        const p = f / (f + e);
        this.margP[y * W + x] = this.margP[y * W + x] + p / 2;
      }
    }
    return true;
  }

  // Pick a branching cell: the unknown cell whose combined marginal is
  // farthest from 1/2 (most decided), lowest index on ties. Also returns
  // the value its marginal favours. Deterministic.
  pickBranchCell(): { pos: number; prefer: number } {
    const { grid } = this;
    let bestConf = -1;
    let bestPos = -1;
    let bestPrefer = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const p = this.margP[i]!;
      const conf = Math.abs(p - 0.5);
      if (conf > bestConf) {
        bestConf = conf;
        bestPos = i;
        bestPrefer = p >= 0.5 ? FILLED : EMPTY;
      }
    }
    return { pos: bestPos, prefer: bestPrefer };
  }

  // Belief propagation (loopy BP with cavity messages): iterate row/column
  // factor marginals (weighted line DPs) and combine them into per-cell
  // beliefs. A factor's message to a cell divides out that cell's own
  // incoming weight, so evidence is never counted twice. `rounds` message
  // rounds; beliefs end up in this.belief. Deterministic. Returns false
  // when some line has no placement fitting the known cells.
  runBP(rounds: number): boolean {
    const { W, H, grid } = this;
    const clamp = (p: number): number =>
      p < 1e-4 ? 1e-4 : p > 1 - 1e-4 ? 1 - 1e-4 : p;
    const clamp6 = (p: number): number =>
      p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p;
    // Cold start from flat beliefs every run: warm-starting from the
    // previous run's messages was measured to amplify confidently-wrong
    // beliefs (belief saturates at 0/1 on the wrong value), so every run
    // restarts from 1/2.
    for (let i = 0; i < grid.length; i++) {
      this.belief[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : 0.5;
      this.rowBel[i] = 0.5;
      this.colBel[i] = 0.5;
    }
    for (let r = 0; r < rounds; r++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x]!;
          const b = this.colBel[y * W + x]!;
          this.wF[x] = clamp(b);
          this.wE[x] = clamp(1 - b);
        }
        if (
          !weightedLineMarginals(
            this.rows[y]!,
            this.rowBuf,
            this.wF,
            this.wE,
            this.tmpP,
          )
        ) {
          return false;
        }
        for (let x = 0; x < W; x++) {
          // Cavity: divide out this cell's own column weight.
          const p = clamp6(this.tmpP[x]!);
          const oddsM = p / (1 - p);
          const oddsW = this.wF[x]! / this.wE[x]!;
          const oddsMsg = oddsM / oddsW;
          this.rowBel[y * W + x] = clamp(oddsMsg / (1 + oddsMsg));
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x]!;
          const b = this.rowBel[y * W + x]!;
          this.wF[y] = clamp(b);
          this.wE[y] = clamp(1 - b);
        }
        if (
          !weightedLineMarginals(
            this.cols[x]!,
            this.colBuf,
            this.wF,
            this.wE,
            this.tmpP,
          )
        ) {
          return false;
        }
        for (let y = 0; y < H; y++) {
          // Cavity: divide out this cell's own row weight.
          const p = clamp6(this.tmpP[y]!);
          const oddsM = p / (1 - p);
          const oddsW = this.wF[y]! / this.wE[y]!;
          const oddsMsg = oddsM / oddsW;
          this.colBel[y * W + x] = clamp(oddsMsg / (1 + oddsMsg));
        }
      }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const pr = clamp(this.rowBel[i]!);
        const pc = clamp(this.colBel[i]!);
        const odds = (pr / (1 - pr)) * (pc / (1 - pc));
        const nb = odds / (1 + odds);
        this.belief[i] = 0.5 * this.belief[i]! + 0.5 * nb;
      }
    }
    return true;
  }

  // Decimation: set the most confident unknown cells (belief at least
  // 1-threshold, or at most threshold), up to `cap` cells, most confident
  // first. Returns how many were set. Caller must propagate afterwards.
  // The most confident unknown cells (belief at least 1-threshold or at
  // most threshold), most confident first, up to `cap`. Returns positions
  // only; the caller decides what values to set, so a batch can be tried
  // as a branch (and flipped cells retried) instead of committed blindly.
  decimateBatch(threshold: number, cap: number): number[] {
    const { grid } = this;
    const cands: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const b = this.belief[i]!;
      if (b >= 1 - threshold || b <= threshold) cands.push(i);
    }
    cands.sort((a, b) => {
      const ca = Math.abs(this.belief[a]! - 0.5);
      const cb = Math.abs(this.belief[b]! - 0.5);
      if (cb !== ca) return cb - ca;
      return a - b;
    });
    return cands.slice(0, cap);
  }

  // Fix the most confident unknown cells (belief at least 1-threshold or
  // at most threshold), most confident first, up to `cap`. Returns how
  // many cells were set. The caller propagates afterwards.
  decimate(threshold: number, cap: number): number {
    const batch = this.decimateBatch(threshold, cap);
    for (const pos of batch) {
      this.grid[pos] = this.belief[pos]! >= 0.5 ? FILLED : EMPTY;
    }
    return batch.length;
  }


  // Full probing: for every unknown cell, try both values with propagation
  // on a copy. A value that contradicts forces the other; when both trials
  // survive, every cell the two trial grids agree on is set too (agreement
  // probing). Repeats passes until a pass forces nothing. `budget` caps the
  // total probe trials for the whole puzzle (deterministic); running out
  // just stops probing, it is never a contradiction. Returns false only on
  // a real contradiction. A trial that completes the grid is adopted.
  probeAll(budget: { probes: number; probeLimit: number }): boolean {
    const { W, grid } = this;
    let progress = true;
    while (progress) {
      progress = false;
      for (let pos = 0; pos < grid.length; pos++) {
        if (grid[pos] !== UNKNOWN) continue;
        if (budget.probes >= budget.probeLimit) return true;
        const y = Math.floor(pos / W);
        const x = pos - y * W;
        budget.probes += 2;
        let fillOk = true;
        let emptyOk = true;
        const t1 = this.clone();
        t1.grid[pos] = FILLED;
        if (!t1.propagate([y], [x])) fillOk = false;
        else if (t1.unknownCount() === 0) {
          grid.set(t1.grid);
          return true;
        }
        const t2 = this.clone();
        t2.grid[pos] = EMPTY;
        if (!t2.propagate([y], [x])) emptyOk = false;
        else if (t2.unknownCount() === 0) {
          grid.set(t2.grid);
          return true;
        }
        if (!fillOk && !emptyOk) return false;
        if (!fillOk) {
          grid[pos] = EMPTY;
          if (!this.propagate([y], [x])) return false;
          progress = true;
        } else if (!emptyOk) {
          grid[pos] = FILLED;
          if (!this.propagate([y], [x])) return false;
          progress = true;
        } else {
          // Agreement: cells both trials settled the same way.
          const rows: number[] = [];
          const cols: number[] = [];
          const rowSeen = new Uint8Array(this.H);
          const colSeen = new Uint8Array(this.W);
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (
              grid[i] === UNKNOWN &&
              t1.grid[i] !== UNKNOWN &&
              t1.grid[i] === t2.grid[i]
            ) {
              grid[i] = t1.grid[i];
              changed = true;
              const cy = Math.floor(i / W);
              const cx = i - cy * W;
              if (!rowSeen[cy]) {
                rowSeen[cy] = 1;
                rows.push(cy);
              }
              if (!colSeen[cx]) {
                colSeen[cx] = 1;
                cols.push(cx);
              }
            }
          }
          if (changed) {
            if (!this.propagate(rows, cols)) return false;
            progress = true;
          }
        }
      }
    }
    return true;
  }
}

// ---------------------------------------------------------------------------
// Search: propagation + full probing at shallow depths + branching, bounded
// by deterministic node and probe budgets (counts, never time).
// ---------------------------------------------------------------------------
interface Budget {
  nodes: number;
  limit: number;
  probes: number;
  probeLimit: number;
}

function search(p: Puzzle, budget: Budget, depth: number): Puzzle | null {
  if (++budget.nodes > budget.limit) return null;
  if (depth === 0) {
    if (!p.propagate(null, null)) return null;
  }
  if (p.unknownCount() === 0) return p;
  // Full probing is only worth its cost on small puzzles, where it often
  // finishes the job; on 60-70 puzzles it burns seconds for ~nothing.
  if (
    depth <= 1 &&
    p.W * p.H <= 2500 &&
    budget.probes < budget.probeLimit
  ) {
    if (!p.probeAll(budget)) return null;
    if (p.unknownCount() === 0) return p;
  }
  if (depth <= 10) {
    // Belief propagation + decimation loop: sharpen beliefs with a cold
    // BP run, fix the most confident cells in small batches (measured:
    // the top few hundred most confident cells are correct), propagate,
    // repeat. A batch that contradicts fails this node, and the search
    // backtracks to the last branch.
    const maxIter = depth === 0 ? 40 : 6;
    for (let iter = 0; iter < maxIter; iter++) {
      if (!p.runBP(6)) return null;
      if (p.decimate(0.05, depth === 0 ? 32 : 8) === 0) break;
      if (!p.propagate(null, null)) return null;
      if (p.unknownCount() === 0) return p;
    }
    if (p.unknownCount() === 0) return p;
    // Branch on the BP beliefs.
    for (let i = 0; i < p.grid.length; i++) {
      if (p.grid[i] === UNKNOWN) p.margP[i] = p.belief[i]!;
    }
  } else if (!p.computeMarginals()) {
    return null;
  }
  const pick = p.pickBranchCell();
  if (pick.pos === -1) return p.unknownCount() === 0 ? p : null;
  const order: number[] = [pick.prefer, pick.prefer === FILLED ? EMPTY : FILLED];
  const y = Math.floor(pick.pos / p.W);
  for (const v of order) {
    const next = p.clone();
    next.grid[pick.pos] = v;
    if (!next.propagate([y], [pick.pos - y * p.W])) continue;
    const r = search(next, budget, depth + 1);
    if (r !== null) return r;
    if (budget.nodes > budget.limit) return null;
  }
  return null;
}

function solvePuzzle(
  W: number,
  H: number,
  rows: number[][],
  cols: number[][],
): Int8Array {
  const cells = W * H;
  // Node budget: solved big puzzles need at most ~55 nodes, so a few
  // hundred is ample headroom; a puzzle that burns thousands of nodes is
  // thrashing (and fails anyway), so cap it instead of letting it eat
  // the whole 60 s wall. The sum stays well inside the wall for the set.
  const limit = Math.floor(300 + Math.floor(cells / 10));
  const budget: Budget = { nodes: 0, limit, probes: 0, probeLimit: 15000 };
  const p = new Puzzle(W, H, rows, cols);
  const solved = search(p, budget, 0);
  if (solved !== null) return solved.grid;
  // Fallback: never leave the instance unanswered. Re-run plain propagation
  // and fill the rest deterministically (row clue totals decide the guess).
  const q = new Puzzle(W, H, rows, cols);
  q.propagate(null, null);
  for (let y = 0; y < H; y++) {
    const total = rows[y]!.reduce((a, b) => a + b, 0);
    const guess = total * 2 >= W ? FILLED : EMPTY;
    for (let x = 0; x < W; x++) {
      if (q.grid[y * W + x] === UNKNOWN) q.grid[y * W + x] = guess;
    }
  }
  return q.grid;
}

// ---------------------------------------------------------------------------
// I/O
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
} {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [W, H] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] =>
    s === '0' ? [] : s.split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < H!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < W!; x++) cols.push(clue(lines[1 + H! + x]!));
  return { W: W!, H: H!, rows, cols };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const { W, H, rows, cols } = parsePuzzle(text);
    const grid = solvePuzzle(W, H, rows, cols);
    const out: string[] = [];
    for (let y = 0; y < H; y++) {
      let line = '';
      for (let x = 0; x < W; x++) line += grid[y * W + x] === FILLED ? '#' : '.';
      out.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), out.join('\n') + '\n');
  }
}

main();
