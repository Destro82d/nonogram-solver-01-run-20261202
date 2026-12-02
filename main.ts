// Nonogram solver.
//
// Method: exact line solving by block-placement DP (forward "ready" and backward
// "suffix" tables) with queue propagation; belief propagation over the row/column
// automaton factors to obtain per-cell beliefs; decimation of the most confident
// cells (each batch checked by exact propagation); depth-first search guided by the
// beliefs, with probing (both values of a cell propagated; contradictions force the
// opposite value, agreements are applied) at every node; and an exact fallback search
// branching on whole placements of the most constrained line. All budgets are
// deterministic work counts (BP iterations, line solves, search nodes), never the
// clock, so two runs on the same set produce byte-identical output. Every instance
// always gets a well-formed grid (a cheapest-placement repair is the last resort).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const UNK = 0, FIL = 1, EMP = 2;
const BUDGET = { budget: true };
const CAP = 1e9;
const INF = 1e9;
const PLACEMENT_BRANCH_MAX = 64;

// ---- line DP --------------------------------------------------------------
// ready[j][i]: first j blocks placed in cells [0,i) and position i is "ready"
// (i == 0 or cell i-1 is empty in the placement). suf[j][i]: blocks j.. placed in
// cells [i,n) given position i is ready from the left. fitM[j][s]: block j fits at s.
function makeLine(clue, n, isRow, idx) {
  return { clue, n, isRow, idx, k: clue.length, tot: 0, fill: new Float64Array(n) };
}

const prefE = new Int32Array(512);
const prefF = new Int32Array(512);
let ready = new Uint8Array(8192);
let suf = new Uint8Array(8192);
let fitM = new Uint8Array(8192);
let cntR = new Float64Array(8192);
let cntS = new Float64Array(8192);
const diff = new Float64Array(512);

function ensureScratch(need) {
  if (ready.length >= need) return;
  let cap = ready.length;
  while (cap < need) cap *= 2;
  ready = new Uint8Array(cap); suf = new Uint8Array(cap); fitM = new Uint8Array(cap);
  cntR = new Float64Array(cap); cntS = new Float64Array(cap);
}

function prepLine(L, cells) {
  const { n, k, clue } = L;
  const W1 = n + 1;
  ensureScratch((k + 1) * W1);
  prefE[0] = 0; prefF[0] = 0;
  for (let i = 0; i < n; i++) {
    prefE[i + 1] = prefE[i] + (cells[i] === EMP ? 1 : 0);
    prefF[i + 1] = prefF[i] + (cells[i] === FIL ? 1 : 0);
  }
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const base = j * W1;
    for (let s = 0; s <= n; s++) {
      fitM[base + s] = s + b <= n && prefE[s + b] - prefE[s] === 0 &&
        (s === 0 || cells[s - 1] !== FIL) && (s + b === n || cells[s + b] !== FIL) ? 1 : 0;
    }
  }
}

function computeReadySuf(L, cells) {
  const { n, k, clue } = L;
  const W1 = n + 1;
  ready.fill(0, 0, (k + 1) * W1);
  suf.fill(0, 0, (k + 1) * W1);
  ready[0] = 1;
  for (let i = 1; i <= n; i++) ready[i] = ready[i - 1] && cells[i - 1] !== FIL ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const base = j * W1, pb = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      if (cells[i - 1] === FIL) continue;
      const s = i - 1 - b;
      ready[base + i] = ready[base + i - 1] || (s >= 0 && ready[pb + s] && fitM[pb + s]) ? 1 : 0;
    }
  }
  suf[k * W1 + n] = 1;
  for (let i = n - 1; i >= 0; i--) suf[k * W1 + i] = suf[k * W1 + i + 1] && cells[i] !== FIL ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const base = j * W1, nb = (j + 1) * W1;
    for (let i = n - 1; i >= 0; i--) {
      let v = cells[i] !== FIL && suf[base + i + 1] ? 1 : 0;
      if (!v && fitM[base + i]) v = i + b === n ? (j === k - 1 ? 1 : 0) : suf[nb + i + b + 1];
      suf[base + i] = v;
    }
  }
}

// Solve one line exactly; writes forced values into out. False on contradiction.
function lineSolve(L, cells, out) {
  const { n, k, clue } = L;
  const W1 = n + 1;
  prepLine(L, cells);
  computeReadySuf(L, cells);
  if (!suf[0]) return false;
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const base = j * W1, nb = (j + 1) * W1;
    for (let s = 0; s + b <= n; s++) {
      if (!ready[base + s] || !fitM[base + s]) continue;
      if (!(s + b === n ? j === k - 1 : suf[nb + s + b + 1])) continue;
      diff[s] += 1; diff[s + b] -= 1;
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) {
    cover += diff[p];
    const canF = cover > 0;
    let canE = false;
    if (cells[p] !== FIL) {
      for (let j = 0; j <= k; j++) {
        // j blocks placed in [0,p): ready at p, or block j-1 ends exactly at p
        let placed = ready[j * W1 + p];
        if (!placed && j > 0) {
          const s = p - clue[j - 1];
          if (s >= 0 && ready[(j - 1) * W1 + s] && fitM[(j - 1) * W1 + s]) placed = 1;
        }
        if (placed && suf[j * W1 + p + 1]) { canE = true; break; }
      }
    }
    if (!canF && !canE) return false;
    out[p] = canF && canE ? UNK : canF ? FIL : EMP;
  }
  return true;
}

// Placement count (capped) and per-cell filled-placement counts.
function lineCounts(L, cells) {
  const { n, k, clue } = L;
  const W1 = n + 1;
  prepLine(L, cells);
  cntR.fill(0, 0, (k + 1) * W1);
  cntS.fill(0, 0, (k + 1) * W1);
  cntR[0] = 1;
  for (let i = 1; i <= n; i++) cntR[i] = cells[i - 1] !== FIL ? cntR[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    const base = j * W1, pb = (j - 1) * W1;
    for (let i = 1; i <= n; i++) {
      if (cells[i - 1] === FIL) continue;
      const s = i - 1 - b;
      let v = cntR[base + i - 1];
      if (s >= 0 && fitM[pb + s]) v += cntR[pb + s];
      cntR[base + i] = Math.min(CAP, v);
    }
  }
  cntS[k * W1 + n] = 1;
  for (let i = n - 1; i >= 0; i--) cntS[k * W1 + i] = cells[i] !== FIL ? cntS[k * W1 + i + 1] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    const base = j * W1, nb = (j + 1) * W1;
    for (let i = n - 1; i >= 0; i--) {
      let v = cells[i] !== FIL ? cntS[base + i + 1] : 0;
      if (fitM[base + i]) v += i + b === n ? (j === k - 1 ? 1 : 0) : cntS[nb + i + b + 1];
      cntS[base + i] = Math.min(CAP, v);
    }
  }
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const base = j * W1, nb = (j + 1) * W1;
    for (let s = 0; s + b <= n; s++) {
      if (!fitM[base + s]) continue;
      const pre = cntR[base + s];
      if (!pre) continue;
      const post = s + b === n ? (j === k - 1 ? 1 : 0) : cntS[nb + s + b + 1];
      if (!post) continue;
      const w = Math.min(CAP, pre * post);
      diff[s] += w; diff[s + b] -= w;
    }
  }
  let cover = 0;
  for (let p = 0; p < n; p++) { cover += diff[p]; L.fill[p] = Math.min(CAP, cover); }
  L.tot = cntS[0];
  return L.tot;
}

// Enumerate placements (cell arrays) of a line, up to limit.
function enumeratePlacements(L, cells, limit) {
  const { n, k, clue } = L;
  const W1 = n + 1;
  prepLine(L, cells);
  computeReadySuf(L, cells);
  const out = [];
  const starts = new Int32Array(k);
  const dfs = (j, gapFrom) => {
    if (out.length >= limit) return;
    if (j === k) {
      const arr = new Int8Array(n).fill(EMP);
      for (let t = 0; t < k; t++) for (let p = starts[t]; p < starts[t] + clue[t]; p++) arr[p] = FIL;
      out.push(arr);
      return;
    }
    const b = clue[j];
    for (let s = gapFrom; s + b <= n; s++) {
      if (prefF[s] - prefF[gapFrom] !== 0) break;
      if (!fitM[j * W1 + s]) continue;
      if (!(s + b === n ? j === k - 1 : suf[(j + 1) * W1 + s + b + 1])) continue;
      starts[j] = s;
      dfs(j + 1, s + b + 1);
      if (out.length >= limit) return;
    }
  };
  dfs(0, 0);
  return out;
}

// Cheapest placement of a line against soft cell values (repair only).
function lineBestPlacement(L, cells, out) {
  const { n, k, clue } = L;
  const W1 = n + 1;
  const cost = new Float64Array((k + 1) * W1).fill(INF);
  const choice = new Int8Array((k + 1) * W1);
  prepLine(L, cells);
  cost[0] = 0;
  for (let i = 1; i <= n; i++) cost[i] = cost[i - 1] + (cells[i - 1] === FIL ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const b = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let best = cost[j * W1 + i - 1] + (cells[i - 1] === FIL ? 1 : 0);
      let ch = 0;
      const s = i - 1 - b;
      if (s >= 0 && cost[(j - 1) * W1 + s] < INF) {
        const c = cost[(j - 1) * W1 + s] + (prefE[s + b] - prefE[s]) + (cells[i - 1] === FIL ? 1 : 0);
        if (c < best) { best = c; ch = 1; }
      }
      cost[j * W1 + i] = best;
      choice[j * W1 + i] = ch;
    }
  }
  let j = k, i = n;
  let endAtN = false;
  if (k > 0) {
    const b = clue[k - 1];
    const s = n - b;
    if (s >= 0 && cost[(k - 1) * W1 + s] + (prefE[n] - prefE[s]) < cost[k * W1 + n]) endAtN = true;
  }
  for (let p = 0; p < n; p++) out[p] = EMP;
  if (endAtN) {
    const b = clue[k - 1];
    for (let p = n - b; p < n; p++) out[p] = FIL;
    j = k - 1; i = n - b;
  }
  while (j > 0 && i > 0) {
    if (choice[j * W1 + i] === 1) {
      const b = clue[j - 1];
      for (let p = i - 1 - b; p < i - 1; p++) out[p] = FIL;
      i = i - 1 - b;
      j--;
    } else i--;
  }
}

// ---- puzzle ---------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n').map((l) => l.trim());
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const clue = (l) => (l === '0' || l === '' ? [] : l.split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  const rowLines = rows.map((c, y) => makeLine(c, W, true, y));
  const colLines = cols.map((c, x) => makeLine(c, H, false, x));
  return { W, H, rows, cols, rowLines, colLines, allLines: [...rowLines, ...colLines], textHash: hashText(text) };
}

const LC = new Int8Array(512);
const LO = new Int8Array(512);

function extract(P, L, grid) {
  if (L.isRow) {
    const off = L.idx * P.W;
    for (let x = 0; x < P.W; x++) LC[x] = grid[off + x];
  } else {
    for (let y = 0; y < P.H; y++) LC[y] = grid[y * P.W + L.idx];
  }
}

function lineId(P, L) { return L.isRow ? L.idx : P.H + L.idx; }

function clueOf(get, n) {
  const out = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (get(i) === FIL) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}
const sameClue = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

// Propagate to fixpoint. init: array of lines to start from, or null = all.
// changed (optional array) collects indices of cells set from UNK.
function propagate(P, grid, init, work, changed, conflict) {
  const queue = [];
  const inq = new Uint8Array(P.H + P.W);
  const push = (L) => {
    const id = lineId(P, L);
    if (!inq[id]) { inq[id] = 1; queue.push(L); }
  };
  if (init === null) for (const L of P.allLines) push(L);
  else for (const L of init) push(L);
  let head = 0;
  while (head < queue.length) {
    const L = queue[head++];
    inq[lineId(P, L)] = 0;
    work.n++;
    if (work.n > work.limit) throw BUDGET;
    extract(P, L, grid);
    let hasUnk = false;
    for (let i = 0; i < L.n; i++) if (LC[i] === UNK) { hasUnk = true; break; }
    if (!hasUnk) {
      if (!sameClue(clueOf((t) => LC[t], L.n), L.clue)) { if (conflict) conflict.line = L; return false; }
      continue;
    }
    if (!lineSolve(L, LC, LO)) { if (conflict) conflict.line = L; return false; }
    if (L.isRow) {
      const off = L.idx * P.W;
      for (let x = 0; x < P.W; x++) {
        if (LO[x] !== UNK && grid[off + x] === UNK) {
          grid[off + x] = LO[x];
          if (changed) changed.push(off + x);
          push(P.colLines[x]);
        }
      }
    } else {
      for (let y = 0; y < P.H; y++) {
        const i = y * P.W + L.idx;
        if (LO[y] !== UNK && grid[i] === UNK) {
          grid[i] = LO[y];
          if (changed) changed.push(i);
          push(P.rowLines[y]);
        }
      }
    }
  }
  return true;
}

function computeCountsAll(P, grid, work) {
  for (const L of P.allLines) {
    work.n++;
    if (work.n > work.limit) throw BUDGET;
    extract(P, L, grid);
    lineCounts(L, LC);
  }
}

function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) c++;
  return c;
}

function badLineCount(P, grid) {
  let bad = 0;
  for (let y = 0; y < P.H; y++) if (!sameClue(clueOf((x) => grid[y * P.W + x], P.W), P.rows[y])) bad++;
  for (let x = 0; x < P.W; x++) if (!sameClue(clueOf((y) => grid[y * P.W + x], P.H), P.cols[x])) bad++;
  return bad;
}
function verify(P, grid) { return badLineCount(P, grid) === 0; }

// Probing: probe unknown cells; a contradiction on one value forces the other,
// cells both probes agree on are applied. opts: {rounds, probesPerRound, useCounts}.
function probeAll(P, grid, work, opts, stats) {
  let branchCell = -1, branchOrder = [FIL, EMP], bestScore = -1, branchMin = -1;
  if (!opts.assumeFixpoint && !propagate(P, grid, null, work, null)) return { status: 'contradiction', branchCell, branchOrder, branchMin };
  let unk = countUnknown(grid);
  for (let round = 0; round < opts.rounds; round++) {
    if (unk === 0) return { status: 'solved', branchCell, branchOrder, branchMin };
    const unknowns = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) unknowns.push(i);
    if (opts.useCounts) {
      computeCountsAll(P, grid, work);
      unknowns.sort((a, b) => {
        const sa = Math.log(P.rowLines[(a / P.W) | 0].tot + 1) + Math.log(P.colLines[a % P.W].tot + 1);
        const sb = Math.log(P.rowLines[(b / P.W) | 0].tot + 1) + Math.log(P.colLines[b % P.W].tot + 1);
        return sa - sb || a - b;
      });
      // probing pays off on constrained lines; skip cells whose lines both
      // still have many placements (their probes rarely contradict or agree)
      const constrained = unknowns.filter((i) =>
        Math.min(P.rowLines[(i / P.W) | 0].tot, P.colLines[i % P.W].tot) <= 32);
      if (constrained.length > 0) unknowns.splice(0, unknowns.length, ...constrained);
    } else {
      const rowUnk = new Int32Array(P.H), colUnk = new Int32Array(P.W);
      for (const i of unknowns) { rowUnk[(i / P.W) | 0]++; colUnk[i % P.W]++; }
      const score = new Float64Array(grid.length);
      for (const i of unknowns) {
        const y = (i / P.W) | 0, x = i % P.W;
        let adj = 0;
        if (x > 0 && grid[i - 1] === FIL) adj++;
        if (x + 1 < P.W && grid[i + 1] === FIL) adj++;
        if (y > 0 && grid[i - P.W] === FIL) adj++;
        if (y + 1 < P.H && grid[i + P.W] === FIL) adj++;
        score[i] = (rowUnk[y] + colUnk[x]) * 4 - adj;
      }
      unknowns.sort((a, b) => score[a] - score[b] || a - b);
    }
    let progress = false;
    let probes = 0;
    for (const cell of unknowns) {
      if (grid[cell] !== UNK) continue;
      if (probes >= opts.probesPerRound) break;
      probes++;
      stats.probes++;
      const y = (cell / P.W) | 0, x = cell % P.W;
      const lines = [P.rowLines[y], P.colLines[x]];
      const gA = grid.slice(); gA[cell] = FIL;
      const chA = [];
      if (!propagate(P, gA, lines, work, chA)) {
        grid[cell] = EMP; unk--;
        const ch = [];
        if (!propagate(P, grid, lines, work, ch)) return { status: 'contradiction', branchCell, branchOrder, branchMin };
        unk -= ch.length;
        progress = true;
        continue;
      }
      const gB = grid.slice(); gB[cell] = EMP;
      const chB = [];
      if (!propagate(P, gB, lines, work, chB)) {
        grid[cell] = FIL; unk--;
        const ch = [];
        if (!propagate(P, grid, lines, work, ch)) return { status: 'contradiction', branchCell, branchOrder, branchMin };
        unk -= ch.length;
        progress = true;
        continue;
      }
      const agree = [];
      for (const i of chA) if (grid[i] === UNK && gB[i] === gA[i]) agree.push(i);
      const score = Math.min(chA.length, chB.length) * 100000 + (chA.length + chB.length);
      if (score > bestScore) {
        bestScore = score;
        branchMin = Math.min(chA.length, chB.length);
        branchCell = cell;
        branchOrder = chA.length >= chB.length ? [FIL, EMP] : [EMP, FIL];
      }
      if (agree.length > 0) {
        const agreeLines = [];
        const seen = new Uint8Array(P.H + P.W);
        for (const i of agree) {
          grid[i] = gA[i];
          unk--;
          const ay = (i / P.W) | 0, ax = i % P.W;
          if (!seen[ay]) { seen[ay] = 1; agreeLines.push(P.rowLines[ay]); }
          if (!seen[P.H + ax]) { seen[P.H + ax] = 1; agreeLines.push(P.colLines[ax]); }
        }
        const ch = [];
        if (!propagate(P, grid, agreeLines, work, ch)) return { status: 'contradiction', branchCell, branchOrder, branchMin };
        unk -= ch.length;
        progress = true;
      }
    }
    if (unk === 0) return { status: 'solved', branchCell, branchOrder, branchMin };
    if (!progress) break;
  }
  return { status: unk === 0 ? 'solved' : 'stuck', branchCell, branchOrder, branchMin };
}

// ---- belief propagation ---------------------------------------------------
function buildAutomaton(L) {
  const k = L.k;
  let S = k + 1;
  const bOff = [];
  for (let j = 0; j < k; j++) { bOff.push(S); S += L.clue[j]; }
  const tE = new Int16Array(S).fill(-1);
  const tF = new Int16Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let j = 0; j <= k; j++) { tE[j] = j; if (j < k) tF[j] = bOff[j]; }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= L.clue[j]; r++) {
      const s = bOff[j] + r - 1;
      if (r < L.clue[j]) tF[s] = s + 1; else tE[s] = j + 1;
    }
  }
  accept[k] = 1;
  if (k > 0) accept[bOff[k - 1] + L.clue[k - 1] - 1] = 1;
  L.S = S; L.tE = tE; L.tF = tF; L.accept = accept;
  L.fwd = new Float64Array((L.n + 1) * S);
  L.bwd = new Float64Array((L.n + 1) * S);
  L.wF = new Float64Array(L.n);
  L.wE = new Float64Array(L.n);
  L.inLLR = new Float64Array(L.n);
  L.outLLR = new Float64Array(L.n);
}

// Factor -> variable messages for one line (automaton forward/backward with
// per-position normalization). Returns false if the factor is infeasible.
function factorUpdate(L) {
  const { n, S, tE, tF, accept, fwd, bwd, wF, wE, inLLR, outLLR } = L;
  for (let p = 0; p < n; p++) {
    const llr = inLLR[p] < -35 ? -35 : inLLR[p] > 35 ? 35 : inLLR[p];
    wF[p] = 1 / (1 + Math.exp(-llr));
    wE[p] = 1 - wF[p];
  }
  fwd.fill(0);
  fwd[0] = 1;
  // Normalization is folded into the next step's weights (the stored rows stay
  // bounded, and the zF/zE ratio is invariant to the per-position scale).
  let invPrev = 1;
  for (let p = 0; p < n; p++) {
    const base = p * S, nb = (p + 1) * S;
    const we = wE[p] * invPrev, wf = wF[p] * invPrev;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const v = fwd[base + s];
      if (!v) continue;
      const te = tE[s]; if (te >= 0) { fwd[nb + te] += v * we; sum += v * we; }
      const tf = tF[s]; if (tf >= 0) { fwd[nb + tf] += v * wf; sum += v * wf; }
    }
    if (sum <= 0) return false;
    invPrev = 1 / sum;
  }
  bwd.fill(0);
  let sumN = 0;
  for (let s = 0; s < S; s++) { bwd[n * S + s] = accept[s]; sumN += accept[s]; }
  if (sumN <= 0) return false;
  let invNext = 1 / sumN;
  for (let p = n - 1; p >= 0; p--) {
    const base = p * S, nb = (p + 1) * S;
    const we = wE[p] * invNext, wf = wF[p] * invNext;
    let zF = 0, zE = 0;
    for (let s = 0; s < S; s++) {
      const v = fwd[base + s];
      if (!v) continue;
      const tf = tF[s]; if (tf >= 0) zF += v * bwd[nb + tf];
      const te = tE[s]; if (te >= 0) zE += v * bwd[nb + te];
    }
    if (zF <= 0 && zE <= 0) return false;
    const llr = Math.log((zF + 1e-300) / (zE + 1e-300));
    outLLR[p] = llr < -30 ? -30 : llr > 30 ? 30 : llr;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const te = tE[s]; if (te >= 0) v += we * bwd[nb + te];
      const tf = tF[s]; if (tf >= 0) v += wf * bwd[nb + tf];
      bwd[base + s] = v;
      sum += v;
    }
    if (sum <= 0) return false;
    invNext = 1 / sum;
  }
  return true;
}

function runBP(P, fixed, rowMsg, colMsg, maxIters, tol) {
  const prior = new Float64Array(P.W * P.H);
  for (let i = 0; i < prior.length; i++) prior[i] = fixed[i] === FIL ? 30 : fixed[i] === EMP ? -30 : 0;
  let iters = 0;
  for (; iters < maxIters; iters++) {
    let maxChange = 0;
    for (const L of P.rowLines) {
      const off = L.idx * P.W;
      for (let x = 0; x < P.W; x++) L.inLLR[x] = colMsg[off + x] + prior[off + x];
      if (!factorUpdate(L)) return { ok: false, iters };
      for (let x = 0; x < P.W; x++) {
        const nv = 0.65 * L.outLLR[x] + 0.35 * rowMsg[off + x];
        const d = Math.abs(nv - rowMsg[off + x]);
        if (d > maxChange) maxChange = d;
        rowMsg[off + x] = nv;
      }
    }
    for (const L of P.colLines) {
      for (let y = 0; y < P.H; y++) L.inLLR[y] = rowMsg[y * P.W + L.idx] + prior[y * P.W + L.idx];
      if (!factorUpdate(L)) return { ok: false, iters };
      for (let y = 0; y < P.H; y++) {
        const i = y * P.W + L.idx;
        const nv = 0.65 * L.outLLR[y] + 0.35 * colMsg[i];
        const d = Math.abs(nv - colMsg[i]);
        if (d > maxChange) maxChange = d;
        colMsg[i] = nv;
      }
    }
    if (maxChange < tol) { iters++; break; }
  }
  return { ok: true, iters };
}
// Exact per-line placement marginals under a uniform placement prior for
// that line alone (factorUpdate with prior-only input). Unlike BP beliefs,
// these never saturate on a wrong cluster: a cell that half the line's
// placements fill has marginal LLR near 0.
function lineMarginals(P, grid, work) {
  for (const L of P.allLines) {
    if (!L.marg) L.marg = new Float64Array(L.n);
    extract(P, L, grid);
    for (let p = 0; p < L.n; p++) L.inLLR[p] = LC[p] === FIL ? 30 : LC[p] === EMP ? -30 : 0;
    factorUpdate(L);
    L.marg.set(L.outLLR);
    work.n++;
  }
}

// ---- searches -------------------------------------------------------------
const NODELIMIT = { nodeLimit: true };

function dfsBelief(P, grid, bel, depth, work, stats, nodeBudget, bpState) {
  stats.nodes++;
  if (stats.nodes > nodeBudget) throw NODELIMIT;
  // At depth 1, refresh beliefs with BP under this node's fixings: static
  // beliefs mislead the search where decimation was wrong.
  let belHere = bel;
  let savedMsgs = null;
  if (bpState && depth <= 3 && stats.bpRecomputes < 12 && work.n < bpState.budget * 0.7) {
    savedMsgs = { row: bpState.rowMsg.slice(), col: bpState.colMsg.slice() };
    const rb = runBP(P, grid, bpState.rowMsg, bpState.colMsg, 15, 2e-3);
    stats.bpIters += rb.iters;
    stats.bpRecomputes++;
    work.n += rb.iters * bpState.unitsPerIter;
    if (work.n > work.limit) throw BUDGET;
    belHere = new Float64Array(grid.length);
    for (let i = 0; i < grid.length; i++) belHere[i] = bpState.rowMsg[i] + bpState.colMsg[i];
  }
  const restore = () => {
    if (savedMsgs) {
      bpState.rowMsg.set(savedMsgs.row);
      bpState.colMsg.set(savedMsgs.col);
    }
  };
  const opts = depth === 0
    ? { rounds: 4, probesPerRound: 200, useCounts: true, assumeFixpoint: true }
    : depth <= 2
      ? { rounds: 2, probesPerRound: 48, useCounts: true, assumeFixpoint: true }
      : { rounds: 1, probesPerRound: 12, useCounts: false, assumeFixpoint: true };
  const r = probeAll(P, grid, work, opts, stats);
  if (r.status === 'contradiction') { restore(); return null; }
  if (r.status === 'solved') { restore(); return grid; }
  let cell = -1, bestBel = -1;
  if (r.branchCell >= 0 && r.branchMin >= 2 && grid[r.branchCell] === UNK) {
    cell = r.branchCell;
  } else {
    // branch on a most-uncertain cell when one exists: it splits belief
    // clusters early instead of diving into a possibly wrong cluster
    let minBel = Infinity;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNK) continue;
      const ab = Math.abs(belHere[i]);
      if (ab < minBel) { minBel = ab; cell = i; }
      if (ab > bestBel) bestBel = ab;
    }
    if (minBel > 2.5) {
      cell = -1;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNK) continue;
        if (Math.abs(belHere[i]) === bestBel) { cell = i; break; }
      }
    }
  }
  if (cell < 0) { restore(); return null; }
  const order = belHere[cell] >= 0 ? [FIL, EMP] : [EMP, FIL];
  const y = (cell / P.W) | 0, x = cell % P.W;
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    if (!propagate(P, g, [P.rowLines[y], P.colLines[x]], work, null)) continue;
    const res = dfsBelief(P, g, belHere, depth + 1, work, stats, nodeBudget, bpState);
    if (res) { restore(); return res; }
  }
  restore();
  return null;
}

function smallestComponent(P, grid) {
  const parent = new Int32Array(P.H + P.W);
  for (let i = 0; i < parent.length; i++) parent[i] = i;
  const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNK) continue;
    const ra = find((i / P.W) | 0), rb = find(P.H + (i % P.W));
    if (ra !== rb) parent[ra] = rb;
  }
  const size = new Map();
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNK) continue;
    const r = find((i / P.W) | 0);
    size.set(r, (size.get(r) || 0) + 1);
  }
  let bestRoot = -1, bestSize = Infinity;
  for (const [r, s] of size) if (s < bestSize || (s === bestSize && r < bestRoot)) { bestSize = s; bestRoot = r; }
  return { root: bestRoot, find };
}

// Exact fallback: probing + placement branching on the most constrained line of
// the smallest unknown component.
// Cost tables counting only UNK-cell mismatches between a placement of L
// (consistent with gridCells) and the LS pattern lsCells: fixed cells are
// already-decided discrepancies, so the lower-bound arithmetic needs the
// remaining (UNK) mismatch counts. Fills costF/costB and prefEGs (prefix of
// UNK cells where the LS pattern is EMP).
let costF = new Float64Array(8192);
let costB = new Float64Array(8192);
function lineCostTablesU(L, gridCells, lsCells) {
  const { n, k } = L; const W1 = n + 1;
  if (costF.length < (k + 1) * W1) { costF = new Float64Array((k + 1) * W1 * 2); costB = new Float64Array((k + 1) * W1 * 2); }
  prepLine(L, gridCells);
  prefEGs[0] = 0;
  for (let i = 0; i < n; i++) prefEGs[i + 1] = prefEGs[i] + (gridCells[i] === UNK && lsCells[i] === EMP ? 1 : 0);
  const eCost = (p) => gridCells[p] === FIL ? INF : (gridCells[p] === UNK && lsCells[p] === FIL ? 1 : 0);
  costF.fill(INF, 0, (k + 1) * W1); costB.fill(INF, 0, (k + 1) * W1);
  costF[0] = 0;
  for (let i = 1; i <= n; i++) {
    const e = eCost(i - 1);
    costF[i] = costF[i - 1] >= INF || e >= INF ? INF : costF[i - 1] + e;
  }
  for (let j = 1; j <= k; j++) {
    const b = L.clue[j - 1];
    for (let i = 1; i <= n; i++) {
      const e = eCost(i - 1);
      let best = INF;
      if (e < INF && costF[j * W1 + i - 1] < INF) best = costF[j * W1 + i - 1] + e;
      const s0 = i - 1 - b;
      if (s0 >= 0 && e < INF && costF[(j - 1) * W1 + s0] < INF && prefE[s0 + b] - prefE[s0] === 0) {
        const c = costF[(j - 1) * W1 + s0] + (prefEGs[s0 + b] - prefEGs[s0]) + e;
        if (c < best) best = c;
      }
      costF[j * W1 + i] = best;
    }
  }
  costB[k * W1 + n] = 0;
  for (let i = n - 1; i >= 0; i--) {
    const e = eCost(i);
    costB[k * W1 + i] = e >= INF || costB[k * W1 + i + 1] >= INF ? INF : e + costB[k * W1 + i + 1];
  }
  for (let j = k - 1; j >= 0; j--) {
    const b = L.clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let best = INF;
      const e = eCost(i);
      if (e < INF && costB[j * W1 + i + 1] < INF) best = e + costB[j * W1 + i + 1];
      if (i + b <= n && prefE[i + b] - prefE[i] === 0) {
        let suffix = INF;
        if (i + b === n) suffix = j === k - 1 ? 0 : INF;
        else {
          const e2 = eCost(i + b);
          if (e2 < INF && costB[(j + 1) * W1 + i + b + 1] < INF) suffix = e2 + costB[(j + 1) * W1 + i + b + 1];
        }
        if (suffix < INF) {
          const c = (prefEGs[i + b] - prefEGs[i]) + suffix;
          if (c < best) best = c;
        }
      }
      costB[j * W1 + i] = best;
    }
  }
  return costB[0];
}
// Enumerate placements of L consistent with gridCells in increasing UNK-cell
// Hamming distance to lsCells, up to K placements within minCost+maxExtra.
function enumerateByCostU(L, gridCells, lsCells, K, maxExtra) {
  const { n, k } = L; const W1 = n + 1;
  const minCost = lineCostTablesU(L, gridCells, lsCells);
  if (minCost >= INF) return [];
  const eCost = (p) => gridCells[p] === FIL ? INF : (gridCells[p] === UNK && lsCells[p] === FIL ? 1 : 0);
  const out = [];
  const starts = new Int32Array(k);
  const dfs = (j, pos, costSoFar, bound) => {
    if (out.length >= K) return;
    if (j === k) {
      if (costB[k * W1 + pos] < INF) {
        const total = costSoFar + costB[k * W1 + pos];
        if (total <= bound) {
          const arr = new Int8Array(n).fill(EMP);
          for (let t = 0; t < k; t++) for (let p = starts[t]; p < starts[t] + L.clue[t]; p++) arr[p] = FIL;
          out.push({ pl: arr, cost: total });
        }
      }
      return;
    }
    const b = L.clue[j];
    for (let s = pos; s + b <= n; s++) {
      if (prefF[s] - prefF[pos] !== 0) break;
      if (prefE[s + b] - prefE[s] !== 0) continue;
      let emptySum = 0;
      for (let p = pos; p < s; p++) emptySum += eCost(p);
      const blockCost = prefEGs[s + b] - prefEGs[s];
      let suffix = INF;
      if (s + b === n) suffix = j === k - 1 ? 0 : INF;
      else {
        const e2 = eCost(s + b);
        if (e2 < INF && costB[(j + 1) * W1 + s + b + 1] < INF) suffix = e2 + costB[(j + 1) * W1 + s + b + 1];
      }
      if (suffix >= INF) continue;
      if (costSoFar + emptySum + blockCost + suffix > bound) continue;
      starts[j] = s;
      dfs(j + 1, s + b + 1, costSoFar + emptySum + blockCost + (s + b < n ? eCost(s + b) : 0), bound);
      if (out.length >= K) return;
    }
  };
  for (let extra = 0; extra <= maxExtra && out.length < K; extra++) {
    out.length = 0;
    dfs(0, 0, 0, minCost + extra);
  }
  out.sort((a, b) => a.cost - b.cost);
  return out;
}

// Limited-discrepancy search around the LS grid: find a solution within D
// flipped cells of the LS grid. Lower bound: each remaining flip fixes at
// most one unit of row cost and one of column cost, so flips still needed
// >= ceil(sum of per-line UNK min costs / 2). Probing and propagation fix
// cells exactly; those fixings count as discrepancies when they disagree
// with the LS grid.
function lsLds(P, grid, work, stats, lsGrid, bel, D, d, depth) {
  stats.nodes++;
  const opts = depth === 0
    ? { rounds: 2, probesPerRound: 64, useCounts: true, assumeFixpoint: true }
    : depth <= 2
      ? { rounds: 2, probesPerRound: 32, useCounts: true, assumeFixpoint: true }
      : { rounds: 1, probesPerRound: 16, useCounts: false, assumeFixpoint: true };
  const r = probeAll(P, grid, work, opts, stats);
  if (r.status === 'contradiction') return null;
  if (r.status === 'solved') return grid;
  // recount discrepancies after probing fixings
  d = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNK && grid[i] !== lsGrid[i]) d++;
  if (d > D) return null;
  computeCountsAll(P, grid, work);
  let sumCost = 0, branchLine = null, branchCost = Infinity;
  for (const L of P.allLines) {
    extract(P, L, grid);
    const gridCells = LC.slice(0, L.n);
    extract(P, L, lsGrid);
    const lsCells = LC.slice(0, L.n);
    const mc = lineCostTablesU(L, gridCells, lsCells);
    work.n++;
    if (mc >= INF) return null;
    sumCost += mc;
    if (mc > 0 && (mc < branchCost || (mc === branchCost && branchLine && L.tot < branchLine.tot))) {
      branchLine = L; branchCost = mc;
    }
  }
  if (d + Math.ceil(sumCost / 2) > D) return null;
  if (!branchLine) {
    const merged = grid.slice();
    for (let i = 0; i < merged.length; i++) if (merged[i] === UNK) merged[i] = lsGrid[i];
    return verify(P, merged) ? merged : null;
  }
  const L = branchLine;
  extract(P, L, grid);
  const gridCells = LC.slice(0, L.n);
  extract(P, L, lsGrid);
  const lsCells = LC.slice(0, L.n);
  const placements = enumerateByCostU(L, gridCells, lsCells, 24, 2);
  work.n += placements.length;
  const candidates = [];
  for (let pi = 0; pi < placements.length; pi++) {
    const pl = placements[pi].pl;
    const g = grid.slice();
    const initLines = [];
    const seen = new Uint8Array(P.H + P.W);
    if (L.isRow) {
      const off = L.idx * P.W;
      for (let x = 0; x < P.W; x++) {
        if (g[off + x] === UNK) {
          g[off + x] = pl[x];
          if (!seen[P.H + x]) { seen[P.H + x] = 1; initLines.push(P.colLines[x]); }
        }
      }
    } else {
      for (let y = 0; y < P.H; y++) {
        const i = y * P.W + L.idx;
        if (g[i] === UNK) {
          g[i] = pl[y];
          if (!seen[y]) { seen[y] = 1; initLines.push(P.rowLines[y]); }
        }
      }
    }
    const ch = [];
    if (!propagate(P, g, initLines, work, ch)) continue;
    let nd = 0;
    for (let i = 0; i < g.length; i++) if (g[i] !== UNK && g[i] !== lsGrid[i]) nd++;
    if (nd > D) continue;
    candidates.push({ g, cost: placements[pi].cost, pi, nd });
  }
  candidates.sort((a, b) => a.cost - b.cost || a.pi - b.pi);
  for (const c of candidates) {
    const res = lsLds(P, c.g, work, stats, lsGrid, bel, D, c.nd, depth + 1);
    if (res) return res;
  }
  return null;
}

function searchExact(P, grid, depth, work, stats, nodeBudget) {
  stats.nodes++;
  if (stats.nodes > nodeBudget) throw BUDGET;
  const opts = depth === 0
    ? { rounds: 3, probesPerRound: 240, useCounts: true, assumeFixpoint: true }
    : depth <= 2
      ? { rounds: 3, probesPerRound: 120, useCounts: true, assumeFixpoint: true }
      : { rounds: 1, probesPerRound: 40, useCounts: false, assumeFixpoint: true };
  const r = probeAll(P, grid, work, opts, stats);
  if (r.status === 'contradiction') return null;
  if (r.status === 'solved') return grid;
  computeCountsAll(P, grid, work);
  const comp = smallestComponent(P, grid);
  let minLine = null;
  for (const L of P.allLines) {
    if (comp.find(lineId(P, L)) !== comp.root) continue;
    extract(P, L, grid);
    let hasUnk = false;
    for (let i = 0; i < L.n; i++) if (LC[i] === UNK) { hasUnk = true; break; }
    if (!hasUnk) continue;
    if (!minLine || L.tot < minLine.tot) minLine = L;
  }
  if (!minLine) return grid;
  if (minLine.tot <= PLACEMENT_BRANCH_MAX) {
    extract(P, minLine, grid);
    const cellsCopy = LC.slice(0, minLine.n);
    const placements = enumeratePlacements(minLine, cellsCopy, PLACEMENT_BRANCH_MAX);
    work.n += placements.length;
    const unkBefore = countUnknown(grid);
    const candidates = [];
    for (let pi = 0; pi < placements.length; pi++) {
      const g = grid.slice();
      const initLines = [];
      const seen = new Uint8Array(P.H + P.W);
      const pl = placements[pi];
      let setCount = 0;
      if (minLine.isRow) {
        const off = minLine.idx * P.W;
        for (let x = 0; x < P.W; x++) {
          if (g[off + x] === UNK) {
            g[off + x] = pl[x]; setCount++;
            if (!seen[P.H + x]) { seen[P.H + x] = 1; initLines.push(P.colLines[x]); }
          }
        }
      } else {
        for (let y = 0; y < P.H; y++) {
          const i = y * P.W + minLine.idx;
          if (g[i] === UNK) {
            g[i] = pl[y]; setCount++;
            if (!seen[y]) { seen[y] = 1; initLines.push(P.rowLines[y]); }
          }
        }
      }
      const ch = [];
      if (!propagate(P, g, initLines, work, ch)) continue;
      candidates.push({ g, unk: unkBefore - setCount - ch.length, pi });
    }
    candidates.sort((a, b) => a.unk - b.unk || a.pi - b.pi);
    for (const c of candidates) {
      const res = searchExact(P, c.g, depth + 1, work, stats, nodeBudget);
      if (res) return res;
    }
    return null;
  }
  let cell = -1;
  let order = [FIL, EMP];
  if (r.branchCell >= 0 && grid[r.branchCell] === UNK &&
      comp.find((r.branchCell / P.W) | 0) === comp.root) {
    cell = r.branchCell;
    order = r.branchOrder;
  } else {
    let bestBal = -1;
    const L = minLine;
    for (let p = 0; p < L.n; p++) {
      const i = L.isRow ? L.idx * P.W + p : p * P.W + L.idx;
      if (grid[i] !== UNK) continue;
      const bal = Math.min(L.fill[p], L.tot - L.fill[p]);
      if (bal > bestBal) {
        bestBal = bal;
        cell = i;
        order = L.fill[p] * 2 >= L.tot ? [FIL, EMP] : [EMP, FIL];
      }
    }
  }
  if (cell < 0) return null;
  const y = (cell / P.W) | 0, x = cell % P.W;
  for (const v of order) {
    const g = grid.slice();
    g[cell] = v;
    if (!propagate(P, g, [P.rowLines[y], P.colLines[x]], work, null)) continue;
    const res = searchExact(P, g, depth + 1, work, stats, nodeBudget);
    if (res) return res;
  }
  return null;
}

// Last-resort completion: alternate cheapest row/column placements, keep the best.
function repair(P, start) {
  const grid = start.slice();
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNK) grid[i] = EMP;
  let best = grid.slice();
  let bestBad = badLineCount(P, best);
  for (let iter = 0; iter < 40 && bestBad > 0; iter++) {
    for (const L of P.allLines) {
      extract(P, L, grid);
      const cells = LC.slice(0, L.n);
      lineBestPlacement(L, cells, LO);
      if (L.isRow) {
        const off = L.idx * P.W;
        for (let x = 0; x < P.W; x++) grid[off + x] = LO[x];
      } else {
        for (let y = 0; y < P.H; y++) grid[y * P.W + L.idx] = LO[y];
      }
    }
    const bad = badLineCount(P, grid);
    if (bad < bestBad) { bestBad = bad; best = grid.slice(); }
  }
  return best;
}

// ---- local search (energy = sum of per-line min mismatches) ----
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function hashText(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
const HC = new Int8Array(512);
function extractHard(P, L, hard) {
  if (L.isRow) { const off = L.idx * P.W; for (let x = 0; x < P.W; x++) HC[x] = hard[off + x]; }
  else for (let y = 0; y < P.H; y++) HC[y] = hard[y * P.W + L.idx];
}
let costR = new Float64Array(8192);
let cntMin = new Float64Array(8192);
const prefEGs = new Int32Array(512);
function minCostSample(L, hardCells, gridCells, rng, out) {
  const { n, k } = L; const W1 = n + 1;
  ensureScratch((k + 1) * W1);
  if (costR.length < (k + 1) * W1) { costR = new Float64Array((k + 1) * W1 * 2); cntMin = new Float64Array((k + 1) * W1 * 2); }
  prepLine(L, hardCells);
  prefEGs[0] = 0;
  for (let i = 0; i < n; i++) prefEGs[i + 1] = prefEGs[i] + (gridCells[i] === EMP ? 1 : 0);
  const emptyCost = (p) => hardCells[p] === FIL ? INF : gridCells[p] === FIL ? 1 : 0;
  costR.fill(INF, 0, (k + 1) * W1); cntMin.fill(0, 0, (k + 1) * W1);
  costR[0] = 0; cntMin[0] = 1;
  for (let i = 1; i <= n; i++) {
    const ec = emptyCost(i - 1);
    costR[i] = costR[i - 1] >= INF || ec >= INF ? INF : costR[i - 1] + ec;
    cntMin[i] = costR[i] < INF ? cntMin[i - 1] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const b = L.clue[j - 1];
    for (let i = 1; i <= n; i++) {
      const ec = emptyCost(i - 1);
      let best = INF, cnt = 0;
      if (ec < INF && costR[j * W1 + i - 1] < INF) { best = costR[j * W1 + i - 1] + ec; cnt = cntMin[j * W1 + i - 1]; }
      const s = i - 1 - b;
      if (s >= 0 && ec < INF && costR[(j - 1) * W1 + s] < INF && prefE[s + b] - prefE[s] === 0) {
        const c = costR[(j - 1) * W1 + s] + (prefEGs[s + b] - prefEGs[s]) + ec;
        if (c < best) { best = c; cnt = cntMin[(j - 1) * W1 + s]; }
        else if (c === best) cnt = Math.min(CAP, cnt + cntMin[(j - 1) * W1 + s]);
      }
      costR[j * W1 + i] = best; cntMin[j * W1 + i] = cnt;
    }
  }
  let termCost = costR[k * W1 + n], termCnt = cntMin[k * W1 + n], endAtN = false;
  if (k > 0) {
    const b = L.clue[k - 1]; const s = n - b;
    if (s >= 0 && costR[(k - 1) * W1 + s] < INF && prefE[n] - prefE[s] === 0) {
      const c = costR[(k - 1) * W1 + s] + (prefEGs[n] - prefEGs[s]);
      if (c < termCost) { termCost = c; termCnt = cntMin[(k - 1) * W1 + s]; endAtN = true; }
      else if (c === termCost) termCnt = Math.min(CAP, termCnt + cntMin[(k - 1) * W1 + s]);
    }
  }
  for (let p = 0; p < n; p++) out[p] = EMP;
  let j = k, i = n;
  if (endAtN || (k > 0 && termCnt > cntMin[k * W1 + n] && rng() * termCnt >= cntMin[k * W1 + n])) {
    const b = L.clue[k - 1];
    for (let p = n - b; p < n; p++) out[p] = FIL;
    j = k - 1; i = n - b;
  }
  while (j > 0 && i > 0) {
    const ec = emptyCost(i - 1);
    const b = L.clue[j - 1]; const s = i - 1 - b;
    const cur = costR[j * W1 + i];
    let wEmpty = 0, wBlock = 0;
    if (ec < INF && costR[j * W1 + i - 1] + ec === cur) wEmpty = cntMin[j * W1 + i - 1];
    if (s >= 0 && ec < INF && prefE[s + b] - prefE[s] === 0 && costR[(j - 1) * W1 + s] + (prefEGs[s + b] - prefEGs[s]) + ec === cur) wBlock = cntMin[(j - 1) * W1 + s];
    if (wBlock > 0 && rng() * (wEmpty + wBlock) < wBlock) {
      for (let p = s; p < s + b; p++) out[p] = FIL;
      i = s; j--;
    } else i--;
  }
  return termCost;
}
function makeLS(P, grid, hard) {
  for (const L of P.allLines) {
    L.F = new Float64Array((L.k + 1) * (L.n + 1));
    L.B = new Float64Array((L.k + 1) * (L.n + 1));
    L.prefEG = new Int32Array(L.n + 1);
    L.prefEH = new Int32Array(L.n + 1);
    L.gc = new Int8Array(L.n);
    L.hc = new Int8Array(L.n);
    L.empCost = new Float64Array(L.n);
    L.filCost = new Float64Array(L.n);
    L.cost = 0;
    extractHard(P, L, hard);
    for (let i = 0; i < L.n; i++) L.hc[i] = HC[i];
  }
  function recompute(L) {
    const { n, k } = L; const W1 = n + 1;
    extract(P, L, grid);
    for (let i = 0; i < n; i++) L.gc[i] = LC[i];
    const gc = L.gc, hc = L.hc;
    L.prefEG[0] = 0; L.prefEH[0] = 0;
    for (let i = 0; i < n; i++) {
      L.prefEG[i + 1] = L.prefEG[i] + (gc[i] === EMP ? 1 : 0);
      L.prefEH[i + 1] = L.prefEH[i] + (hc[i] === EMP ? 1 : 0);
    }
    const F = L.F, B = L.B;
    F.fill(INF); B.fill(INF);
    F[0] = 0;
    for (let i = 1; i <= n; i++) {
      const e = hc[i - 1] === FIL ? INF : gc[i - 1] === FIL ? 1 : 0;
      F[i] = F[i - 1] >= INF || e >= INF ? INF : F[i - 1] + e;
    }
    for (let j = 1; j <= k; j++) {
      const b = L.clue[j - 1];
      for (let i = 1; i <= n; i++) {
        const e = hc[i - 1] === FIL ? INF : gc[i - 1] === FIL ? 1 : 0;
        let best = INF;
        if (e < INF && F[j * W1 + i - 1] < INF) best = F[j * W1 + i - 1] + e;
        const s = i - 1 - b;
        if (s >= 0 && e < INF && F[(j - 1) * W1 + s] < INF && L.prefEH[s + b] - L.prefEH[s] === 0) {
          const c = F[(j - 1) * W1 + s] + (L.prefEG[s + b] - L.prefEG[s]) + e;
          if (c < best) best = c;
        }
        F[j * W1 + i] = best;
      }
    }
    B[k * W1 + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      const e = hc[i] === FIL ? INF : gc[i] === FIL ? 1 : 0;
      B[k * W1 + i] = e >= INF || B[k * W1 + i + 1] >= INF ? INF : e + B[k * W1 + i + 1];
    }
    for (let j = k - 1; j >= 0; j--) {
      const b = L.clue[j];
      for (let i = n - 1; i >= 0; i--) {
        let best = INF;
        const e = hc[i] === FIL ? INF : gc[i] === FIL ? 1 : 0;
        if (e < INF && B[j * W1 + i + 1] < INF) best = e + B[j * W1 + i + 1];
        if (i + b <= n && L.prefEH[i + b] - L.prefEH[i] === 0) {
          let suffix = INF;
          if (i + b === n) suffix = j === k - 1 ? 0 : INF;
          else {
            const e2 = hc[i + b] === FIL ? INF : gc[i + b] === FIL ? 1 : 0;
            if (e2 < INF && B[(j + 1) * W1 + i + b + 1] < INF) suffix = e2 + B[(j + 1) * W1 + i + b + 1];
          }
          if (suffix < INF) {
            const c = (L.prefEG[i + b] - L.prefEG[i]) + suffix;
            if (c < best) best = c;
          }
        }
        B[j * W1 + i] = best;
      }
    }
    L.cost = B[0];
    for (let p = 0; p < n; p++) {
      let best = INF;
      for (let j = 0; j <= k; j++) {
        if (F[j * W1 + p] < INF && B[j * W1 + p + 1] < INF) best = Math.min(best, F[j * W1 + p] + B[j * W1 + p + 1]);
        if (j > 0) {
          const b = L.clue[j - 1]; const s = p - b;
          if (s >= 0 && F[(j - 1) * W1 + s] < INF && L.prefEH[s + b] - L.prefEH[s] === 0 && B[j * W1 + p + 1] < INF) {
            best = Math.min(best, F[(j - 1) * W1 + s] + (L.prefEG[s + b] - L.prefEG[s]) + B[j * W1 + p + 1]);
          }
        }
      }
      L.empCost[p] = best;
      L.filCost[p] = INF;
    }
    for (let j = 0; j < k; j++) {
      const b = L.clue[j];
      const deque = [];
      let head = 0;
      for (let p = 0; p < n; p++) {
        const s = p;
        if (s + b <= n) {
          let w = INF;
          if (F[j * W1 + s] < INF && L.prefEH[s + b] - L.prefEH[s] === 0) {
            let suffix = INF;
            if (s + b === n) suffix = j === k - 1 ? 0 : INF;
            else {
              const e2 = hc[s + b] === FIL ? INF : gc[s + b] === FIL ? 1 : 0;
              if (e2 < INF && B[(j + 1) * W1 + s + b + 1] < INF) suffix = e2 + B[(j + 1) * W1 + s + b + 1];
            }
            if (suffix < INF) w = F[j * W1 + s] + (L.prefEG[s + b] - L.prefEG[s]) + suffix;
          }
          while (deque.length > head && deque[deque.length - 1].w >= w) deque.pop();
          deque.push({ s, w });
        }
        while (deque.length > head && deque[head].s < p - b + 1) head++;
        if (deque.length > head) {
          const cand = deque[head].w;
          if (cand < L.filCost[p]) L.filCost[p] = cand;
        }
      }
    }
    return L.cost;
  }
  function flippedCost(L, p) {
    return L.gc[p] === FIL
      ? Math.min(L.empCost[p], L.filCost[p] + 1)
      : Math.min(L.filCost[p] - 1, L.empCost[p] + 1);
  }
  return { recompute, flippedCost };
}
// Min-conflicts/SA hybrid on the line-mismatch energy, seeded from the BP
// sign grid. Deterministic: PRNG seeded by the puzzle text hash, step budget
// (never wall time). Returns the best grid and its energy; line costs on the
// returned grid are refreshed for the DFS guide.
function lsFinish(P, hard, startGrid, work, stepBudget, seed) {
  const rng = mulberry32(seed);
  const grid = startGrid.slice();
  const LS = makeLS(P, grid, hard);
  let E = 0;
  for (const L of P.allLines) E += LS.recompute(L);
  let best = grid.slice(); let bestE = E;
  const flip = (cell) => {
    const y = (cell / P.W) | 0, x = cell % P.W;
    const Lr = P.rowLines[y], Lc = P.colLines[x];
    grid[cell] = grid[cell] === FIL ? EMP : FIL;
    const oR = Lr.cost, oC = Lc.cost;
    E += (LS.recompute(Lr) - oR) + (LS.recompute(Lc) - oC);
  };
  const pickBadLine = () => {
    let tot = 0;
    for (const L of P.allLines) tot += L.cost;
    if (tot === 0) return null;
    let r = rng() * tot;
    for (const L of P.allLines) { r -= L.cost; if (r <= 0) return L; }
    return P.allLines[P.allLines.length - 1];
  };
  const cycleLen = 3000;
  let step = 0;
  while (step < stepBudget && bestE > 0) {
    const cycleStart = step;
    if (cycleStart > 0) {
      grid.set(best);
      E = 0;
      for (const L of P.allLines) E += LS.recompute(L);
      for (let q = 0; q < 12; q++) {
        const L = pickBadLine();
        if (!L) break;
        const p = (rng() * L.n) | 0;
        const i = L.isRow ? L.idx * P.W + p : p * P.W + L.idx;
        if (hard[i] === UNK) flip(i);
      }
    }
    for (; step < Math.min(stepBudget, cycleStart + cycleLen) && E > 0; step++) {
      work.n += 14;
      const frac = (step - cycleStart) / cycleLen;
      const T = 0.7 * Math.pow(0.04 / 0.7, frac);
      const L = pickBadLine();
      if (!L) break;
      const mv = rng();
      if (mv < 0.75) {
        let bestD = Infinity; const cand = [];
        for (let p = 0; p < L.n; p++) {
          const i = L.isRow ? L.idx * P.W + p : p * P.W + L.idx;
          if (hard[i] !== UNK) continue;
          const y = (i / P.W) | 0, x = i % P.W;
          const d = (LS.flippedCost(P.rowLines[y], x) - P.rowLines[y].cost) + (LS.flippedCost(P.colLines[x], y) - P.colLines[x].cost);
          if (d < bestD) { bestD = d; cand.length = 0; cand.push(i); }
          else if (d === bestD) cand.push(i);
        }
        if (cand.length === 0) continue;
        if (bestD <= 0 || rng() < Math.exp(-bestD / T)) flip(cand[(rng() * cand.length) | 0]);
      } else if (mv < 0.85) {
        const p = (rng() * L.n) | 0;
        const i = L.isRow ? L.idx * P.W + p : p * P.W + L.idx;
        if (hard[i] !== UNK) continue;
        const y = (i / P.W) | 0, x = i % P.W;
        const d = (LS.flippedCost(P.rowLines[y], x) - P.rowLines[y].cost) + (LS.flippedCost(P.colLines[x], y) - P.colLines[x].cost);
        if (d <= 0 || rng() < Math.exp(-d / T)) flip(i);
      } else if (mv < 0.95) {
        // block shift: move one block of the line's min-cost placement by a
        // few cells - the coordinated flip that single-cell moves cannot do
        const gc = L.gc.slice();
        minCostSample(L, L.hc, gc, rng, LO);
        const runs = [];
        let runStart = -1;
        for (let p = 0; p <= L.n; p++) {
          const v = p < L.n ? LO[p] : EMP;
          if (v === FIL && runStart < 0) runStart = p;
          if (v !== FIL && runStart >= 0) { runs.push([runStart, p - 1]); runStart = -1; }
        }
        if (runs.length === 0) continue;
        const [a, b] = runs[(rng() * runs.length) | 0];
        const shift = [-3, -2, -1, 1, 2, 3][(rng() * 6) | 0];
        const na = a + shift, nb = b + shift;
        if (na < 0 || nb >= L.n) continue;
        let ok = true;
        for (const [ra, rb] of runs) {
          if (ra === a && rb === b) continue;
          if (na <= rb + 1 && nb >= ra - 1) { ok = false; break; }
        }
        if (!ok) continue;
        const flips = [];
        for (let p = 0; p < L.n; p++) {
          const target = (p >= na && p <= nb) ? FIL : (p >= a && p <= b) ? EMP : gc[p];
          if (target !== gc[p]) {
            const i = L.isRow ? L.idx * P.W + p : p * P.W + L.idx;
            if (hard[i] !== UNK) { ok = false; break; }
            flips.push(i);
          }
        }
        if (!ok || flips.length === 0) continue;
        const savedE = E;
        for (const i of flips) flip(i);
        if (!(E <= savedE || rng() < Math.exp(-(E - savedE) / T))) {
          for (const i of flips) flip(i);
        }
      } else {
        const savedGrid = grid.slice();
        const savedE = E;
        const gc = L.gc.slice();
        minCostSample(L, L.hc, gc, rng, LO);
        const changed = [];
        if (L.isRow) {
          const off = L.idx * P.W;
          for (let x = 0; x < P.W; x++) if (grid[off + x] !== LO[x]) { grid[off + x] = LO[x]; changed.push(off + x); }
        } else {
          for (let y = 0; y < P.H; y++) { const i = y * P.W + L.idx; if (grid[i] !== LO[y]) { grid[i] = LO[y]; changed.push(i); } }
        }
        const touched = new Set([lineId(P, L)]);
        for (const ci of changed) touched.add(L.isRow ? P.H + (ci % P.W) : (ci / P.W) | 0);
        let E2 = savedE;
        const oldCosts = new Map();
        for (const id of touched) {
          const LL = id < P.H ? P.rowLines[id] : P.colLines[id - P.H];
          oldCosts.set(id, LL.cost);
          LS.recompute(LL);
        }
        for (const id of touched) {
          const LL = id < P.H ? P.rowLines[id] : P.colLines[id - P.H];
          E2 += LL.cost - oldCosts.get(id);
        }
        const dE = E2 - savedE;
        if (dE <= 0 || rng() < Math.exp(-dE / T)) E = E2;
        else {
          grid.set(savedGrid);
          for (const id of touched) LS.recompute(id < P.H ? P.rowLines[id] : P.colLines[id - P.H]);
          E = savedE;
        }
      }
      if (E < bestE) { bestE = E; best = grid.slice(); }
    }
  }
  grid.set(best);
  for (const L of P.allLines) LS.recompute(L);
  return { grid: best, E: bestE };
}

function solvePuzzle(P, budget) {
  const area = P.W * P.H;
  const tier = area <= 800 ? 0 : area <= 2600 ? 1 : 2;
  const decimTarget = [150, 350, 1000][tier];
  const stats = { nodes: 0, probes: 0, bpIters: 0, decimRounds: 0, phase: 'none', bpRecomputes: 0, lsE: -1 };
  // One deterministic work budget for the whole puzzle: line solves count 1,
  // a BP iteration counts unitsPerIter (its relative cost in line solves).
  const work = { n: 0, limit: budget };
  const hard0 = new Int8Array(area);
  let solved = null;
  let partial = hard0.slice();
  let bel = null;
  let fixed = null;
  try {
    if (!propagate(P, hard0, null, work, null)) {
      // contradictory clues cannot occur for generated puzzles; answer trivially
      return finish(P, repair(P, partial), stats, work);
    }
    partial = hard0.slice();
    if (countUnknown(hard0) === 0) {
      solved = hard0;
      stats.phase = 'propagate';
    } else {
      // belief propagation, then decimation + belief-guided DFS with restarts:
      // each restart perturbs the beliefs deterministically, so a wrong early
      // decimation fix in one restart does not poison the others.
      for (const L of P.allLines) buildAutomaton(L);
      let sumNS = 0;
      for (const L of P.allLines) sumNS += L.n * L.S;
      const unitsPerIter = Math.max(1, Math.round(sumNS / 700));
      const bpIterCap = Math.floor(budget * 0.40 / unitsPerIter);
      const initialIters = Math.min([80, 120, 210][tier], Math.floor(bpIterCap * 0.8));
      const refreshIters = Math.max(10, Math.floor((bpIterCap - initialIters) / 10));
      const rowMsg = new Float64Array(area);
      const colMsg = new Float64Array(area);
      fixed = hard0.slice();
      const bp0 = runBP(P, fixed, rowMsg, colMsg, initialIters, 5e-4);
      stats.bpIters += bp0.iters;
      work.n += bp0.iters * unitsPerIter;
      bel = new Float64Array(area);
      const refreshBel = () => { for (let i = 0; i < area; i++) bel[i] = rowMsg[i] + colMsg[i]; };
      refreshBel();
      // local search from the belief sign grid (large tier): it typically
      // lands within a few mismatches of a solution; exact DFS guided by the
      // LS grid (branch on its bad lines first, LS value first) then closes
      // the small remaining cluster.
      let lsBest = null;
      if (bp0.ok && tier === 2) {
        // slow-converging instances need more BP iterations: measure the
        // sign grid's energy and boost BP when it is still poor
        {
          const sign0 = new Int8Array(area);
          for (let i = 0; i < area; i++) sign0[i] = hard0[i] !== UNK ? hard0[i] : bel[i] >= 0 ? FIL : EMP;
          const LS0 = makeLS(P, sign0, hard0);
          let e0 = 0;
          for (const L of P.allLines) e0 += LS0.recompute(L);
          work.n += 130;
          if (e0 > 60) {
            const bpB = runBP(P, fixed, rowMsg, colMsg, 100, 5e-4);
            stats.bpIters += bpB.iters;
            work.n += bpB.iters * unitsPerIter;
            refreshBel();
          }
        }
        const sign = new Int8Array(area);
        for (let i = 0; i < area; i++) sign[i] = hard0[i] !== UNK ? hard0[i] : bel[i] >= 0 ? FIL : EMP;
        const lsSteps = Math.min(4000, Math.floor(budget * 0.17 / 14));
        // LS portfolio: two seeds land in different clusters; each gets a
        // core search (fix confident LS cells, exact-search the uncertain
        // core, widen the core when the fixings prove wrong)
        const lsPhase = (seed, endFrac) => {
          const ls = lsFinish(P, hard0, sign, work, lsSteps, seed);
          const phaseStart = work.n;
          const phaseEnd = Math.floor(budget * endFrac);
          if (lsBest === null || ls.E < stats.lsE) { lsBest = ls.grid; stats.lsE = ls.E; }
          if (ls.E === 0 && verify(P, ls.grid)) { stats.phase = 'ls'; return ls.grid; }
          const badRow = new Uint8Array(P.H), badCol = new Uint8Array(P.W);
          for (const L of P.rowLines) if (L.cost > 0) badRow[L.idx] = 1;
          for (const L of P.colLines) if (L.cost > 0) badCol[L.idx] = 1;
          // conflict-driven core expansion: start from LS fixings outside an
          // initial core; whenever propagation proves a line unsatisfiable,
          // unfix the LS cells in that line (a wrong fixing must be among
          // them or their perpendicular neighbours). When exact search
          // proves the core unsatisfiable, unfix the most constrained
          // lines and retry.
          const core = new Uint8Array(area);
          for (let i = 0; i < area; i++) {
            const y = (i / P.W) | 0, x = i % P.W;
            if (badRow[y] || badCol[x] || Math.abs(bel[i]) < 3 || (ls.grid[i] === FIL) !== (bel[i] >= 0)) core[i] = 1;
          }
          const unfixLine = (L) => {
            let n = 0;
            for (let p = 0; p < L.n; p++) {
              const i = L.isRow ? L.idx * P.W + p : p * P.W + L.idx;
              if (hard0[i] === UNK && !core[i]) { core[i] = 1; n++; }
            }
            return n;
          };
          const buildAndPropagate = () => {
            for (let iter = 0; iter < 80; iter++) {
              const g = hard0.slice();
              for (let i = 0; i < area; i++) if (g[i] === UNK && !core[i]) g[i] = ls.grid[i];
              const conflict = {};
              if (propagate(P, g, null, work, null, conflict)) return g;
              let n = unfixLine(conflict.line);
              if (n === 0) {
                const L = conflict.line;
                for (let p = 0; p < L.n && n === 0; p++) {
                  n += unfixLine(L.isRow ? P.colLines[p] : P.rowLines[p]);
                }
              }
              if (n === 0) return null;
            }
            return null;
          };
          work.limit = phaseEnd;
          for (let round = 0; round < 5; round++) {
            const g = buildAndPropagate();
            if (!g) return null;
            const res = searchExact(P, g, 0, work, stats, 100000);
            if (res) { stats.phase = 'ls-core'; return res; }
            // core fixings proved wrong: unfix the most constrained lines
            computeCountsAll(P, g, work);
            const lines = P.allLines.filter((L) => L.tot > 1).sort((a, b) => a.tot - b.tot);
            let n = 0;
            for (const L of lines) { n += unfixLine(L); if (n >= 40) break; }
            if (n === 0) return null;
          }
          return null;
        };
        try {
          solved = lsPhase(P.textHash, 0.74);
          if (!solved) solved = lsPhase((P.textHash ^ 0x9e3779b9) >>> 0, 0.94);
        } catch (e) {
          if (e !== BUDGET && e !== NODELIMIT) throw e;
        }
        if (solved && !verify(P, solved)) solved = null;
      }
      work.limit = budget;
      if (bp0.ok && !solved) {
        for (let round = 0; round < 12; round++) {
          if (work.n > budget * 0.9) break;
          const unknowns = [];
          for (let i = 0; i < area; i++) if (fixed[i] === UNK) unknowns.push(i);
          if (unknowns.length <= decimTarget) break;
          unknowns.sort((a, b) => Math.abs(bel[b]) - Math.abs(bel[a]) || a - b);
          let batch = unknowns.filter((i) => Math.abs(bel[i]) >= 7).slice(0, 120);
          if (batch.length === 0) batch = unknowns.filter((i) => Math.abs(bel[i]) >= 5).slice(0, 60);
          if (batch.length === 0) batch = unknowns.slice(0, 12);
          let applied = false;
          while (batch.length > 0) {
            const trial = fixed.slice();
            for (const i of batch) trial[i] = bel[i] >= 0 ? FIL : EMP;
            if (propagate(P, trial, null, work, null)) {
              fixed.set(trial);
              applied = true;
              break;
            }
            if (batch.length === 1) {
              const i = batch[0];
              const trial2 = fixed.slice();
              trial2[i] = bel[i] >= 0 ? EMP : FIL;
              if (propagate(P, trial2, null, work, null)) {
                fixed.set(trial2);
                applied = true;
              }
              break;
            }
            batch = batch.slice(0, Math.max(1, (batch.length / 4) | 0));
          }
          if (!applied) break;
          stats.decimRounds++;
          const bpR = runBP(P, fixed, rowMsg, colMsg, refreshIters, 5e-4);
          stats.bpIters += bpR.iters;
          work.n += bpR.iters * unitsPerIter;
          refreshBel();
          if (!bpR.ok) break;
        }
      }
      // belief-guided DFS from the decimated grid, then from hard0; the exact
      // fallback keeps the last share of the budget
      const bpState = { rowMsg, colMsg, unitsPerIter, budget };
      if (!solved) {
        work.limit = Math.floor(budget * 0.95);
        try {
          solved = dfsBelief(P, fixed.slice(), bel, 0, work, stats, 20000, bpState);
          if (solved) stats.phase = 'bp-dfs';
        } catch (e) {
          if (e !== BUDGET && e !== NODELIMIT) throw e;
        }
      }
      if (!solved) {
        work.limit = Math.floor(budget * 0.98);
        try {
          solved = dfsBelief(P, hard0.slice(), bel, 0, work, stats, 20000, bpState);
          if (solved) stats.phase = 'bp-dfs-hard0';
        } catch (e) {
          if (e !== BUDGET && e !== NODELIMIT) throw e;
        }
      }
      // exact fallback on whatever budget remains
      if (!solved && work.n < budget) {
        work.limit = budget;
        try {
          solved = searchExact(P, hard0.slice(), 0, work, stats, 8000);
          if (solved) stats.phase = 'exact';
        } catch (e) {
          if (e !== BUDGET) throw e;
        }
      }
      if (solved && !verify(P, solved)) solved = null;
      if (!solved) {
        // repair from the best guess available (LS grid beats the sign grid)
        if (lsBest) return finish(P, repair(P, lsBest), stats, work);
        const guess = new Int8Array(area);
        for (let i = 0; i < area; i++) {
          guess[i] = fixed[i] !== UNK ? fixed[i] : bel[i] >= 0 ? FIL : EMP;
        }
        return finish(P, repair(P, guess), stats, work);
      }
    }
  } catch (e) {
    if (e !== BUDGET) throw e;
    if (bel && fixed) {
      const guess = new Int8Array(area);
      for (let i = 0; i < area; i++) {
        guess[i] = fixed[i] !== UNK ? fixed[i] : bel[i] >= 0 ? FIL : EMP;
      }
      return finish(P, repair(P, guess), stats, work);
    }
  }
  return finish(P, solved && verify(P, solved) ? solved : repair(P, partial), stats, work);
}

function finish(P, out, stats, work) {
  const lines = [];
  for (let y = 0; y < P.H; y++) {
    let row = '';
    for (let x = 0; x < P.W; x++) row += out[y * P.W + x] === FIL ? '#' : '.';
    lines.push(row);
  }
  return {
    text: lines.join('\n') + '\n', solved: verify(P, out),
    nodes: stats.nodes, probes: stats.probes, work: work.n,
    bpIters: stats.bpIters, decimRounds: stats.decimRounds, phase: stats.phase, lsE: stats.lsE,
  };
}

// ---- main -----------------------------------------------------------------
const ids = readdirSync(I).sort();
const puzzles = [];
for (const id of ids) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const P = parsePuzzle(text);
  puzzles.push({ id, P });
  mkdirSync(join(O, id), { recursive: true });
  const empty = Array.from({ length: P.H }, () => '.'.repeat(P.W)).join('\n') + '\n';
  writeFileSync(join(O, id, 'solution.txt'), empty);
}
puzzles.sort((a, b) => a.P.W * a.P.H - b.P.W * b.P.H || (a.id < b.id ? -1 : 1));
// Deterministic work pool across the set: per-puzzle caps by tier, scaled
// proportionally so the sum stays inside the pool (bounds worst-case runtime).
const POOL = 1850000;
const capOf = (P) => {
  const area = P.W * P.H;
  return area <= 800 ? 100000 : area <= 2600 ? 300000 : 620000;
};
const sumCaps = puzzles.reduce((acc, { P }) => acc + capOf(P), 0);
const scale = Math.min(1, POOL / sumCaps);
for (const { id, P } of puzzles) {
  try {
    const r = solvePuzzle(P, Math.floor(capOf(P) * scale));
    writeFileSync(join(O, id, 'solution.txt'), r.text);
    console.error(`${id} ${P.W}x${P.H} solved=${r.solved} phase=${r.phase} nodes=${r.nodes} probes=${r.probes} work=${r.work} bpIters=${r.bpIters} decimRounds=${r.decimRounds} lsE=${r.lsE}`);
  } catch (e) {
    console.error(`${id} error ${e && e.message}`);
  }
}
