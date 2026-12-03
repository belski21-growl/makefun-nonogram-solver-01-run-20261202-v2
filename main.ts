// Nonogram solver v2: exact line-DP propagation + loopy belief propagation
// (factor graph over rows/columns, cavity messages from weighted line DP)
// + agreement decimation with shrink/backtrack + BP-guided DFS core search
// + min-conflicts repair. Node 22, stdlib only, no network, no clock:
// every budget is counted in work (line solves / BP passes / nodes /
// steps), never wall-clock, so two runs write byte-identical output.
// SPDX-License-Identifier: MIT
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FILLED = 1;
const EMPTY = 2;
const UNK = 0;

// Work budgets (work = line solves + BP line passes + search nodes + repair steps).
const WORK_CAP_PUZZLE = 350000;
const WORK_CAP_GLOBAL = 1200000;
const BP_ITERS = 12;
const DEC_ROUNDS = 80;
const DEC_BATCH = 32;
const DEC_THRESH = 0.97;
const DFS_CAP = 6000;
const MC_STEPS = 1500;
const MC_MAX_ENERGY = 60;

let globalWork = 0;

// ---- per-puzzle state (reset for every instance) ----
let W = 0;
let H = 0;
let N = 0;
let rows: number[][] = [];
let cols: number[][] = [];
let grid = new Int8Array(0);
let work = 0;
let maxL = 0;
let maxK = 0;
let fwd = new Uint8Array(0);
let bwd = new Uint8Array(0);
let preE = new Int32Array(0);
let preF = new Int32Array(0);
let rowBuf = new Int8Array(0);
let rowOut = new Int8Array(0);
let colBuf = new Int8Array(0);
let colOut = new Int8Array(0);
let mRow = new Float64Array(0);
let mCol = new Float64Array(0);
let belief = new Float64Array(0);
let F = new Float64Array(0);
let B = new Float64Array(0);
let qv = new Float64Array(0);
let logq = new Float64Array(0);
let diffF = new Float64Array(0);
let blkF = new Float64Array(0);
let blkB = new Float64Array(0);
let incR = new Float64Array(0);
let incC = new Float64Array(0);
let belR = new Float64Array(0);
let belC = new Float64Array(0);
let msgTmp = new Float64Array(0);
let newMsg = new Float64Array(0);
let mcDp = new Float64Array(0);
let mcPre = new Int32Array(0);
let mcFlipE = new Int8Array(0);

function resetPuzzle(w: number, h: number, r: number[][], c: number[][]): void {
  W = w; H = h; N = w * h; rows = r; cols = c;
  grid = new Int8Array(N);
  work = 0;
  maxL = Math.max(W, H) + 2;
  let km = 0;
  for (const cl of r) km = Math.max(km, cl.length);
  for (const cl of c) km = Math.max(km, cl.length);
  maxK = km + 2;
  fwd = new Uint8Array((maxK + 1) * (maxL + 1));
  bwd = new Uint8Array((maxK + 1) * (maxL + 2));
  preE = new Int32Array(maxL + 1);
  preF = new Int32Array(maxL + 1);
  rowBuf = new Int8Array(maxL); rowOut = new Int8Array(maxL);
  colBuf = new Int8Array(maxL); colOut = new Int8Array(maxL);
  mRow = new Float64Array(N); mCol = new Float64Array(N); belief = new Float64Array(N);
  F = new Float64Array((maxK + 1) * (maxL + 1));
  B = new Float64Array((maxK + 1) * (maxL + 2));
  qv = new Float64Array(maxL); logq = new Float64Array(maxL);
  diffF = new Float64Array(maxL + 1);
  blkF = new Float64Array((maxK + 1) * (maxL + 1));
  blkB = new Float64Array((maxK + 1) * (maxL + 2));
  incR = new Float64Array(maxL); incC = new Float64Array(maxL);
  belR = new Float64Array(maxL); belC = new Float64Array(maxL);
  msgTmp = new Float64Array(maxL); newMsg = new Float64Array(N);
  mcDp = new Float64Array((maxK + 1) * (maxL + 1));
  mcPre = new Int32Array(maxL + 1); mcFlipE = new Int8Array(maxL);
}

function parsePuzzle(text: string): { w: number; h: number; r: number[][]; c: number[][] } {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const r = lines.slice(1, 1 + h).map(clue);
  const c = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, r, c };
}

function verify(g: Int8Array): boolean {
  for (let y = 0; y < H; y++) {
    let run = 0; const cl: number[] = [];
    for (let x = 0; x < W; x++) {
      if (g[y * W + x] === FILLED) run++;
      else if (run) { cl.push(run); run = 0; }
    }
    if (run) cl.push(run);
    if (cl.length !== rows[y].length) return false;
    for (let i = 0; i < cl.length; i++) if (cl[i] !== rows[y][i]) return false;
  }
  for (let x = 0; x < W; x++) {
    let run = 0; const cl: number[] = [];
    for (let y = 0; y < H; y++) {
      if (g[y * W + x] === FILLED) run++;
      else if (run) { cl.push(run); run = 0; }
    }
    if (run) cl.push(run);
    if (cl.length !== cols[x].length) return false;
    for (let i = 0; i < cl.length; i++) if (cl[i] !== cols[x][i]) return false;
  }
  return true;
}

function countUnk(g: Int8Array): number {
  let n = 0;
  for (let i = 0; i < N; i++) if (g[i] === UNK) n++;
  return n;
}

// ---- exact line solve: forward/backward DP over block placements,
// writes the cells every consistent placement agrees on into out.
// Returns false on contradiction. ----
function solveLine(ln: Int8Array, L: number, cl: number[], out: Int8Array): boolean {
  const k = cl.length;
  fwd.fill(0); bwd.fill(0);
  preE[0] = 0; preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (ln[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (ln[i] === FILLED ? 1 : 0);
  }
  const noE = (a: number, b: number): boolean => preE[b] - preE[a] === 0;
  const noF = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = cl[j - 1]; const base = j * W1; const pb = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (ln[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noE(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && ln[s - 1] !== FILLED && fwd[pb + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = cl[j]; const base = j * W2; const nb = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (ln[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noE(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && ln[e] !== FILLED && bwd[nb + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  const diff = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = cl[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      let left = 0;
      if (j === 0) left = fwd[s];
      else left = (s >= 1 && ln[s - 1] !== FILLED) ? fwd[j * W1 + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = bwd[k * W2 + e];
      else right = (e < L && ln[e] !== FILLED) ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      diff[s]++; diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    const canF = run > 0;
    let canE = false;
    if (ln[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canE = true; break; }
      }
    }
    if (!canF && !canE) return false;
    out[c] = canF && canE ? UNK : canF ? FILLED : EMPTY;
  }
  return true;
}

// Line solving to a fixed point on g (changed in place), from the dirty
// lines given (all of them by default). Returns 'solved' | 'stuck' |
// 'contradiction'.
function propagate(g: Int8Array, drInit?: Uint8Array, dcInit?: Uint8Array): string {
  const rowDirty = drInit ? drInit.slice() : new Uint8Array(H).fill(1);
  const colDirty = dcInit ? dcInit.slice() : new Uint8Array(W).fill(1);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue; rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]; if (rowBuf[x] === UNK) unk++; }
      if (!unk) continue;
      work++;
      if (!solveLine(rowBuf, W, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { g[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue; colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = g[y * W + x]; if (colBuf[y] === UNK) unk++; }
      if (!unk) continue;
      work++;
      if (!solveLine(colBuf, H, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { g[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < N; i++) if (g[i] === UNK) return 'stuck';
  return verify(g) ? 'solved' : 'contradiction';
}

// ---- loopy belief propagation ----
// One line factor: weighted forward/backward DP over placements, where each
// cell's prior comes from the perpendicular factor's message (hard 0/1 for
// fixed cells). Writes the cavity log-odds message for every unknown cell
// into msgOut. Returns false when no placement is consistent.
const CLAMP = 8;
const sig = (t: number): number => 1 / (1 + Math.exp(-t));
const clampT = (t: number): number => t > CLAMP ? CLAMP : t < -CLAMP ? -CLAMP : t;

function lineMessages(fixed: Int8Array, L: number, cl: number[], inc: Float64Array, msgOut: Float64Array): boolean {
  const k = cl.length;
  for (let i = 0; i < L; i++) {
    const t = clampT(inc[i]);
    let p: number;
    if (fixed[i] === FILLED) p = 1;
    else if (fixed[i] === EMPTY) p = 0;
    else p = sig(t);
    if (fixed[i] === UNK) { if (p < 1e-9) p = 1e-9; else if (p > 1 - 1e-9) p = 1 - 1e-9; }
    qv[i] = p; logq[i] = p > 0 && p < 1 ? Math.log(p) : 0;
  }
  // Block products per block j (sliding window with zero count: fixed
  // cells carry hard 0/1 priors, so no division by zero is possible).
  for (let j = 0; j < k; j++) {
    const len = cl[j];
    let prod = 1, zeros = 0;
    for (let c = 0; c < len; c++) { if (qv[c] === 0) zeros++; else prod *= qv[c]; }
    for (let i = len; i <= L; i++) {
      blkF[j * (L + 1) + i] = zeros > 0 ? 0 : prod;
      if (i < L) {
        const out = qv[i - len], inn = qv[i];
        if (out === 0) zeros--; else prod /= out;
        if (inn === 0) zeros++; else prod *= inn;
      }
    }
    prod = 1; zeros = 0;
    for (let c = 0; c < len; c++) { const v = qv[L - len + c]; if (v === 0) zeros++; else prod *= v; }
    for (let i = L - len; i >= 0; i--) {
      blkB[j * (L + 2) + i] = zeros > 0 ? 0 : prod;
      if (i > 0) {
        const out = qv[i + len - 1], inn = qv[i - 1];
        if (out === 0) zeros--; else prod /= out;
        if (inn === 0) zeros++; else prod *= inn;
      }
    }
  }
  const W1 = L + 1;
  F.fill(0); B.fill(0);
  F[0] = 1;
  for (let i = 1; i <= L; i++) F[i] = F[i - 1] * (1 - qv[i - 1]);
  for (let j = 1; j <= k; j++) {
    const len = cl[j - 1]; const base = j * W1; const pb = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = F[base + i - 1] * (1 - qv[i - 1]);
      const s = i - len;
      if (s >= 0) {
        const bp = blkF[(j - 1) * W1 + i];
        let left = 0;
        if (j === 1) left = F[s];
        else left = (s >= 1) ? F[pb + s - 1] * (1 - qv[s - 1]) : 0;
        v += left * bp;
      }
      F[base + i] = v;
    }
  }
  const Z = F[k * W1 + L];
  if (!(Z > 0) || !isFinite(Z)) return false;
  const W2 = L + 2;
  B[k * W2 + L] = 1;
  for (let i = L - 1; i >= 0; i--) B[k * W2 + i] = B[k * W2 + i + 1] * (1 - qv[i]);
  for (let j = k - 1; j >= 0; j--) {
    const len = cl[j]; const base = j * W2; const nb = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = (1 - qv[i]) * B[base + i + 1];
      const e = i + len;
      if (e <= L) {
        const bp = blkB[j * W2 + i];
        let right = 0;
        if (j === k - 1) right = B[k * W2 + e];
        else right = (e < L) ? (1 - qv[e]) * B[nb + e + 1] : 0;
        v += bp * right;
      }
      B[base + i] = v;
    }
  }
  diffF.fill(0);
  for (let j = 0; j < k; j++) {
    const len = cl[j];
    for (let s = 0; s + len <= L; s++) {
      const bp = blkF[j * W1 + s + len];
      if (!bp) continue;
      let left = 0;
      if (j === 0) left = F[s];
      else left = (s >= 1) ? F[j * W1 + s - 1] * (1 - qv[s - 1]) : 0;
      if (!left) continue;
      const e = s + len;
      let right = 0;
      if (j === k - 1) right = B[k * W2 + e];
      else right = (e < L) ? (1 - qv[e]) * B[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      const w = left * bp * right;
      diffF[s] += w; diffF[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diffF[c];
    if (fixed[c] !== UNK) { msgOut[c] = 0; continue; }
    const fs = run;
    // Direct empty-cavity sum (never Z - fs: catastrophic cancellation
    // when the line is nearly decided).
    let es = 0;
    for (let j = 0; j <= k; j++) es += F[j * W1 + c] * B[j * W2 + c + 1];
    if (fs <= 0) msgOut[c] = -CLAMP;
    else if (es <= 0) msgOut[c] = CLAMP;
    else msgOut[c] = clampT(Math.log(fs) - logq[c] - Math.log(es));
  }
  return true;
}

// One BP sweep (all rows, then all columns), damped 0.5. Returns the
// largest message change, or -1 when a line has no consistent placement.
function bpSweep(g: Int8Array): number {
  let maxd = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) { rowBuf[x] = g[y * W + x]; incR[x] = mCol[y * W + x]; }
    work++;
    if (!lineMessages(rowBuf, W, rows[y], incR, msgTmp)) return -1;
    for (let x = 0; x < W; x++) {
      const old = mRow[y * W + x];
      const nw = 0.5 * old + 0.5 * msgTmp[x];
      newMsg[y * W + x] = nw;
      const d = Math.abs(nw - old); if (d > maxd) maxd = d;
    }
  }
  mRow.set(newMsg);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) { colBuf[y] = g[y * W + x]; incC[y] = mRow[y * W + x]; }
    work++;
    if (!lineMessages(colBuf, H, cols[x], incC, msgTmp)) return -1;
    for (let y = 0; y < H; y++) {
      const idx = y * W + x;
      const old = mCol[idx];
      const nw = 0.5 * old + 0.5 * msgTmp[y];
      newMsg[idx] = nw;
      const d = Math.abs(nw - old); if (d > maxd) maxd = d;
    }
  }
  mCol.set(newMsg);
  for (let i = 0; i < N; i++) belief[i] = mRow[i] + mCol[i];
  return maxd;
}

function runBP(g: Int8Array, iters: number): number {
  let d = 99;
  for (let it = 0; it < iters; it++) {
    d = bpSweep(g);
    if (d < 0) return -1;
    if (d < 0.005) break;
  }
  return d;
}

// Minimum flips to satisfy one line (min-plus DP over placements).
function lineMinFlips(cells: Int8Array, L: number, cl: number[]): number {
  const k = cl.length;
  const INF = 1e9;
  mcPre[0] = 0;
  for (let i = 0; i < L; i++) { mcPre[i + 1] = mcPre[i] + (cells[i] === FILLED ? 1 : 0); mcFlipE[i] = cells[i] === FILLED ? 1 : 0; }
  mcDp[0] = 0;
  for (let i = 1; i <= L; i++) mcDp[i] = mcDp[i - 1] + mcFlipE[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = cl[j - 1]; const base = j * (L + 1); const pb = (j - 1) * (L + 1);
    mcDp[base] = INF;
    for (let i = 1; i <= L; i++) {
      let v = mcDp[base + i - 1] + mcFlipE[i - 1];
      const s = i - len;
      if (s >= 0) {
        let left = 0;
        if (j === 1) left = mcDp[s];
        else left = s >= 1 ? mcDp[pb + s - 1] + mcFlipE[s - 1] : INF;
        const cand = left + (len - (mcPre[i] - mcPre[s]));
        if (cand < v) v = cand;
      }
      mcDp[base + i] = v;
    }
  }
  return mcDp[k * (L + 1) + L];
}

// ---- deterministic seeded PRNG (mulberry32) ----
function mulberry32(a: number): () => number {
  return function (): number {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---- DFS over the remaining core: static BP ranking from core entry,
// propagation-only per node (no BP refresh inside, so nodes stay cheap) ----
let dfs2Nodes = 0;
let dfs2Cap = DFS_CAP;
let dfs2Rank = new Float64Array(0);
let dfs2Order: number[] = [];
let dfs2Exhaustive = true;

function dfs2(g: Int8Array, depth: number, dr?: Uint8Array, dc?: Uint8Array): Int8Array | null {
  if (dfs2Nodes++ > dfs2Cap) { dfs2Exhaustive = false; return null; }
  const st = propagate(g, dr, dc);
  if (st === 'solved') return g;
  if (st === 'contradiction') return null;
  if (depth > 400) { dfs2Exhaustive = false; return null; }
  let best = -1;
  for (let j = 0; j < dfs2Order.length; j++) {
    const i = dfs2Order[j];
    if (g[i] === UNK) { best = i; break; }
  }
  if (best < 0) return null;
  const pref = belief[best] >= 0 ? FILLED : EMPTY;
  const other = pref === FILLED ? EMPTY : FILLED;
  for (const v of [pref, other]) {
    const g2 = g.slice(); g2[best] = v;
    const dr2 = new Uint8Array(H); dr2[(best / W) | 0] = 1;
    const dc2 = new Uint8Array(W); dc2[best % W] = 1;
    const r = dfs2(g2, depth + 1, dr2, dc2);
    if (r) return r;
    if (dfs2Nodes > dfs2Cap) { dfs2Exhaustive = false; return null; }
  }
  return null;
}

// ---- min-conflicts repair: start from the BP-rounded grid, flip cells in
// violated lines to reduce total min-flips energy. Locked cells (fixed by
// exact propagation or decimation) are never flipped. ----
function minConflictsPhase(): boolean {
  runBP(grid, BP_ITERS);
  const g2 = grid.slice();
  const locked = new Uint8Array(N);
  for (let i = 0; i < N; i++) {
    locked[i] = grid[i] !== UNK ? 1 : 0;
    if (g2[i] === UNK) g2[i] = belief[i] >= 0 ? FILLED : EMPTY;
  }
  const rowCost = new Float64Array(H);
  const colCost = new Float64Array(W);
  let energy = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = g2[y * W + x];
    rowCost[y] = lineMinFlips(rowBuf, W, rows[y]); energy += rowCost[y];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = g2[y * W + x];
    colCost[x] = lineMinFlips(colBuf, H, cols[x]); energy += colCost[x];
  }
  if (energy === 0) { grid.set(g2); return verify(grid); }
  if (energy > MC_MAX_ENERGY) return false;
  const rnd = mulberry32(12345);
  const candIdx = new Int32Array(maxL);
  let bestE = energy;
  let sinceBest = 0;
  for (let step = 0; step < MC_STEPS && energy > 0; step++) {
    work += 130;
    if (work > WORK_CAP_PUZZLE) return false;
    if (sinceBest > 600) {
      // Kick: flip 4 random flippable cells in violated lines.
      for (let k = 0; k < 4; k++) {
        let vR = 0, vC = 0;
        for (let y = 0; y < H; y++) if (rowCost[y] > 0) vR++;
        for (let x = 0; x < W; x++) if (colCost[x] > 0) vC++;
        if (vR + vC === 0) break;
        const pick = (rnd() * (vR + vC)) | 0;
        let cell = -1;
        if (pick < vR) {
          let seen = -1;
          for (let y = 0; y < H; y++) {
            if (rowCost[y] > 0 && ++seen === pick) {
              const xs: number[] = [];
              for (let x = 0; x < W; x++) if (!locked[y * W + x]) xs.push(y * W + x);
              if (xs.length) cell = xs[(rnd() * xs.length) | 0];
              break;
            }
          }
        } else {
          let seen = -1;
          for (let x = 0; x < W; x++) {
            if (colCost[x] > 0 && ++seen === pick - vR) {
              const ys: number[] = [];
              for (let y = 0; y < H; y++) if (!locked[y * W + x]) ys.push(y * W + x);
              if (ys.length) cell = ys[(rnd() * ys.length) | 0];
              break;
            }
          }
        }
        if (cell < 0) continue;
        const y = (cell / W) | 0, x = cell % W;
        g2[cell] = g2[cell] === FILLED ? EMPTY : FILLED;
        for (let xx = 0; xx < W; xx++) rowBuf[xx] = g2[y * W + xx];
        const nr = lineMinFlips(rowBuf, W, rows[y]);
        for (let yy = 0; yy < H; yy++) colBuf[yy] = g2[yy * W + x];
        const nc2 = lineMinFlips(colBuf, H, cols[x]);
        energy += (nr + nc2) - (rowCost[y] + colCost[x]);
        rowCost[y] = nr; colCost[x] = nc2;
      }
      sinceBest = 0;
      if (energy < bestE) bestE = energy;
      continue;
    }
    const vLines: number[] = [];
    for (let y = 0; y < H; y++) if (rowCost[y] > 0) vLines.push(y);
    for (let x = 0; x < W; x++) if (colCost[x] > 0) vLines.push(H + x);
    const pick = vLines[(rnd() * vLines.length) | 0];
    const isRow = pick < H;
    const li = isRow ? pick : pick - H;
    let nc = 0;
    if (isRow) { for (let x = 0; x < W; x++) if (!locked[li * W + x]) candIdx[nc++] = li * W + x; }
    else { for (let y = 0; y < H; y++) if (!locked[y * W + li]) candIdx[nc++] = y * W + li; }
    if (nc === 0) continue;
    let bestDelta = Infinity, bestCount = 0, bestCell = -1;
    for (let ci = 0; ci < nc; ci++) {
      const idx = candIdx[ci];
      const y = (idx / W) | 0, x = idx % W;
      const orig = g2[idx];
      g2[idx] = orig === FILLED ? EMPTY : FILLED;
      for (let xx = 0; xx < W; xx++) rowBuf[xx] = g2[y * W + xx];
      const nr = lineMinFlips(rowBuf, W, rows[y]);
      for (let yy = 0; yy < H; yy++) colBuf[yy] = g2[yy * W + x];
      const nc2 = lineMinFlips(colBuf, H, cols[x]);
      const delta = (nr + nc2) - (rowCost[y] + colCost[x]);
      g2[idx] = orig;
      if (delta < bestDelta) { bestDelta = delta; bestCount = 1; bestCell = idx; }
      else if (delta === bestDelta && rnd() < 1 / ++bestCount) bestCell = idx;
    }
    let cell = bestCell;
    if (bestDelta >= 0 && rnd() < 0.2) cell = candIdx[(rnd() * nc) | 0];
    const y = (cell / W) | 0, x = cell % W;
    g2[cell] = g2[cell] === FILLED ? EMPTY : FILLED;
    for (let xx = 0; xx < W; xx++) rowBuf[xx] = g2[y * W + xx];
    const nr = lineMinFlips(rowBuf, W, rows[y]);
    for (let yy = 0; yy < H; yy++) colBuf[yy] = g2[yy * W + x];
    const nc2 = lineMinFlips(colBuf, H, cols[x]);
    energy += (nr + nc2) - (rowCost[y] + colCost[x]);
    rowCost[y] = nr; colCost[x] = nc2;
    if (energy < bestE) { bestE = energy; sinceBest = 0; } else sinceBest++;
  }
  if (energy === 0) { grid.set(g2); return verify(grid); }
  return false;
}

// ---- solve one puzzle ----
// Phase A: BP + decimation (fix the most polarized cells in small
// batches, re-propagate; on contradiction shrink the batch and ban its
// least-confident cell). Phase B: when confidence drops below 0.99,
// DFS the remaining core with the static BP ranking. Phase C:
// min-conflicts repair from the BP-rounded grid.
function solvePuzzle(): boolean {
  let st = propagate(grid);
  if (st === 'solved') return true;
  if (st === 'contradiction') return false;
  const trail: { snap: Int8Array; cells: number[]; vals: number[]; confs: number[]; alt: number }[] = [];
  const banned = new Set<number>();
  let solved = false;
  // Backtrack one trail frame by shrinking the topmost untried batch:
  // drop its least-confident cell (banned from future batch fixes) and
  // keep the rest fixed. Each shrink bans one cell, so repeated
  // contradictions make monotone progress.
  const backtrack = (): string => {
    while (trail.length > 0) {
      const fr = trail[trail.length - 1];
      if (fr.alt === 0) {
        fr.alt = 1;
        let li = 0;
        for (let j = 1; j < fr.cells.length; j++) if (fr.confs[j] < fr.confs[li]) li = j;
        banned.add(fr.cells[li]);
        const cells2 = fr.cells.filter((_, j) => j !== li);
        const vals2 = fr.vals.filter((_, j) => j !== li);
        const confs2 = fr.confs.filter((_, j) => j !== li);
        grid.set(fr.snap);
        if (cells2.length === 0) { trail.pop(); continue; }
        trail[trail.length - 1] = { snap: fr.snap, cells: cells2, vals: vals2, confs: confs2, alt: 1 };
        for (let j = 0; j < cells2.length; j++) grid[cells2[j]] = vals2[j];
        const s2 = propagate(grid);
        if (s2 === 'contradiction') continue;
        if (s2 === 'solved') { solved = true; return 'solved'; }
        return 'ok';
      } else {
        trail.pop();
        grid.set(fr.snap);
      }
    }
    return 'exhausted';
  };
  let cooldown = 0;
  for (let round = 1; round <= DEC_ROUNDS && !solved; round++) {
    if (work > WORK_CAP_PUZZLE) break;
    if (cooldown > 0) cooldown--;
    const d = runBP(grid, BP_ITERS);
    if (d < 0) {
      const bs = backtrack();
      if (bs === 'solved') break;
      if (bs === 'exhausted') break;
      continue;
    }
    const unk: number[] = [];
    for (let i = 0; i < N; i++) if (grid[i] === UNK) unk.push(i);
    if (unk.length === 0) { solved = verify(grid); break; }
    unk.sort((a, b) => Math.abs(belief[b]) - Math.abs(belief[a]));
    const topConf = Math.abs(belief[unk[0]]);
    // Phase B: confidence below 0.99 -> DFS the core, do not fix blindly.
    if (topConf < 4.6 && cooldown === 0 && globalWork + work <= WORK_CAP_GLOBAL) {
      dfs2Rank = new Float64Array(N);
      for (let i = 0; i < N; i++) dfs2Rank[i] = Math.abs(belief[i]);
      dfs2Order = [...Array(N).keys()].sort((a, b) => dfs2Rank[b] - dfs2Rank[a]);
      dfs2Nodes = 0; dfs2Exhaustive = true; dfs2Cap = DFS_CAP;
      const r = dfs2(grid.slice(), 0);
      if (r) { grid.set(r); solved = true; break; }
      if (dfs2Exhaustive) {
        const bs = backtrack();
        if (bs === 'solved') break;
        if (bs === 'exhausted') break;
        continue;
      }
      cooldown = 8;
    }
    const batch: number[] = [];
    for (const i of unk) {
      if (banned.has(i)) continue;
      const p = sig(belief[i]);
      if (p >= DEC_THRESH || p <= 1 - DEC_THRESH) batch.push(i);
      if (batch.length >= DEC_BATCH) break;
    }
    if (batch.length === 0) {
      for (const i of unk) if (!banned.has(i)) { batch.push(i); break; }
      if (batch.length === 0) batch.push(unk[0]);
    }
    const snap = grid.slice();
    const vals = batch.map((i) => sig(belief[i]) >= 0.5 ? FILLED : EMPTY);
    const confs = batch.map((i) => Math.abs(belief[i]));
    for (let j = 0; j < batch.length; j++) grid[batch[j]] = vals[j];
    trail.push({ snap, cells: batch, vals, confs, alt: 0 });
    st = propagate(grid);
    if (st === 'solved') { solved = true; break; }
    if (st === 'stuck') continue;
    const bs = backtrack();
    if (bs === 'solved') break;
    if (bs === 'exhausted') break;
  }
  // Phase C: min-conflicts repair from the BP-rounded grid.
  if (!solved && work <= WORK_CAP_PUZZLE && globalWork + work <= WORK_CAP_GLOBAL) {
    solved = minConflictsPhase();
  }
  return solved;
}

function gridText(g: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += g[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---- driver: one run answers every instance of the set ----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  resetPuzzle(p.w, p.h, p.r, p.c);
  solvePuzzle();
  globalWork += work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(grid));
}
