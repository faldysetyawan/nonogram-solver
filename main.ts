// Nonogram solver for make.fun "Build the best nonogram solver" (program/v1).
// Approach: exact line solving (forward/backward DP over block placements, typed arrays) with
// incremental propagation; search splits unknown cells into independent components, probes cells
// (both values + propagation; contradictions and common consequences force cells for free), branches
// on the highest-gain cell, and restarts with seeded randomization when a node budget is exhausted.
// Work budgets are counted in line-solve calls (deterministic across machines, per the rules:
// budget the wall by work, not by the clock). Fixed seeds, no Math.random. Node 22, no deps.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------- parsing ----------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (line) => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------- exact line solving (typed-array DP) ----------
// F[j][i]: first j blocks fit in cells [0,i). B[j][i]: blocks j..k-1 fit in cells [i,n).

const MAXN = 128;
const MAXK = 64;
const F = new Uint8Array((MAXK + 1) * (MAXN + 1));
const B = new Uint8Array((MAXK + 1) * (MAXN + 1));
const filledPre = new Int32Array(MAXN + 1);
const emptyPre = new Int32Array(MAXN + 1);
const canFillBuf = new Uint8Array(MAXN);
const canEmptyBuf = new Uint8Array(MAXN);
const diffBuf = new Int32Array(MAXN + 2);

let lineCalls = 0; // deterministic work counter

function solveLine(s, c) {
  lineCalls++;
  const n = s.length;
  const k = c.length;
  const W = MAXN + 1;
  filledPre[0] = 0;
  emptyPre[0] = 0;
  for (let i = 0; i < n; i++) {
    filledPre[i + 1] = filledPre[i] + (s[i] === FILLED ? 1 : 0);
    emptyPre[i + 1] = emptyPre[i] + (s[i] === EMPTY ? 1 : 0);
  }
  for (let i = 0; i <= n; i++) F[i] = filledPre[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const base = j * W;
    const prev = (j - 1) * W;
    const len = c[j - 1];
    F[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (s[i - 1] !== FILLED && F[base + i - 1]) v = 1;
      else if (i >= len && emptyPre[i] - emptyPre[i - len] === 0) {
        const a = i - len;
        if (a === 0 ? j === 1 : s[a - 1] !== FILLED && F[prev + a - 1]) v = 1;
      }
      F[base + i] = v;
    }
  }
  if (!F[k * W + n]) return false;
  const kBase = k * W;
  for (let i = 0; i <= n; i++) B[kBase + i] = filledPre[n] - filledPre[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const base = j * W;
    const next = (j + 1) * W;
    const len = c[j];
    B[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (s[i] !== FILLED && B[base + i + 1]) v = 1;
      else if (i + len <= n && emptyPre[i + len] - emptyPre[i] === 0) {
        const e = i + len;
        if (e === n ? j === k - 1 : s[e] !== FILLED && B[next + e + 1]) v = 1;
      }
      B[base + i] = v;
    }
  }
  for (let x = 0; x < n; x++) {
    let v = 0;
    for (let j = 0; j <= k; j++) {
      if (F[j * W + x] && B[j * W + x + 1]) { v = 1; break; }
    }
    canEmptyBuf[x] = v;
  }
  diffBuf.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = c[j];
    const fBase = j * W;
    const bBase = (j + 1) * W;
    for (let a = 0; a + len <= n; a++) {
      if (emptyPre[a + len] - emptyPre[a] !== 0) continue;
      if (!(a === 0 ? j === 0 : s[a - 1] !== FILLED && F[fBase + a - 1])) continue;
      const e = a + len;
      if (!(e === n ? j === k - 1 : s[e] !== FILLED && B[bBase + e + 1])) continue;
      diffBuf[a]++;
      diffBuf[e]--;
    }
  }
  let run = 0;
  for (let x = 0; x < n; x++) {
    run += diffBuf[x];
    canFillBuf[x] = run > 0 ? 1 : 0;
    if (!canFillBuf[x] && !canEmptyBuf[x]) return false;
  }
  return true;
}

// ---------- incremental propagation ----------
// seedRows/seedCols: arrays of line indices to start from, or null for all lines.

const lineBuf = new Int8Array(MAXN);

function propagate(puzzle, grid, seedRows, seedCols) {
  const { width, height, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(height);
  const colDirty = new Uint8Array(width);
  if (seedRows === null) { rowDirty.fill(1); colDirty.fill(1); }
  else {
    for (const y of seedRows) rowDirty[y] = 1;
    for (const x of seedCols) colDirty[x] = 1;
  }
  let anyDirty = true;
  while (anyDirty) {
    anyDirty = false;
    for (let y = 0; y < height; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      const base = y * width;
      for (let x = 0; x < width; x++) lineBuf[x] = grid[base + x];
      if (!solveLine(lineBuf.subarray(0, width), rows[y])) return false;
      for (let x = 0; x < width; x++) {
        if (grid[base + x] !== UNKNOWN) continue;
        if (canFillBuf[x] && !canEmptyBuf[x]) {
          grid[base + x] = FILLED; colDirty[x] = 1; anyDirty = true;
        } else if (canEmptyBuf[x] && !canFillBuf[x]) {
          grid[base + x] = EMPTY; colDirty[x] = 1; anyDirty = true;
        }
      }
    }
    for (let x = 0; x < width; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < height; y++) lineBuf[y] = grid[y * width + x];
      if (!solveLine(lineBuf.subarray(0, height), cols[x])) return false;
      for (let y = 0; y < height; y++) {
        const idx = y * width + x;
        if (grid[idx] !== UNKNOWN) continue;
        if (canFillBuf[y] && !canEmptyBuf[y]) {
          grid[idx] = FILLED; rowDirty[y] = 1; anyDirty = true;
        } else if (canEmptyBuf[y] && !canFillBuf[y]) {
          grid[idx] = EMPTY; rowDirty[y] = 1; anyDirty = true;
        }
      }
    }
  }
  return true;
}

// ---------- components of unknown cells ----------

function unknownComponents(puzzle, grid) {
  const { width, height } = puzzle;
  const parent = new Map();
  const find = (a) => {
    let r = a;
    while (parent.get(r) !== r) r = parent.get(r);
    while (parent.get(a) !== r) { const nxt = parent.get(a); parent.set(a, r); a = nxt; }
    return r;
  };
  const union = (a, b) => { const ra = find(a), rb = find(b); if (ra !== rb) parent.set(ra, rb); };
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) parent.set(i, i);
  for (let y = 0; y < height; y++) {
    let first = -1;
    const base = y * width;
    for (let x = 0; x < width; x++) {
      const idx = base + x;
      if (grid[idx] !== UNKNOWN) continue;
      if (first === -1) first = idx; else union(first, idx);
    }
  }
  for (let x = 0; x < width; x++) {
    let first = -1;
    for (let y = 0; y < height; y++) {
      const idx = y * width + x;
      if (grid[idx] !== UNKNOWN) continue;
      if (first === -1) first = idx; else union(first, idx);
    }
  }
  const groups = new Map();
  for (const idx of parent.keys()) {
    const r = find(idx);
    if (!groups.has(r)) groups.set(r, []);
    groups.get(r).push(idx);
  }
  return [...groups.values()];
}

// ---------- search ----------

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

let workDeadline = Infinity; // in lineCalls units, per puzzle
let nodeBudget = 0;
let nodesUsed = 0;

function outOfBudget() {
  return lineCalls > workDeadline;
}

function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

function probe(puzzle, grid, cell, value) {
  const copy = grid.slice();
  copy[cell] = value;
  const y = (cell / puzzle.width) | 0;
  const x = cell % puzzle.width;
  return propagate(puzzle, copy, [y], [x]) ? copy : null;
}

// grid must already be propagated. Returns solved grid or null.
function dfs(puzzle, grid, rng) {
  const { width, height } = puzzle;
  for (;;) {
    const comps = unknownComponents(puzzle, grid);
    if (comps.length === 0) return grid;
    comps.sort((a, b) => a.length - b.length);
    const comp = comps[0];
    const rowUnknown = new Int32Array(height);
    const colUnknown = new Int32Array(width);
    for (const idx of comp) {
      rowUnknown[(idx / width) | 0]++;
      colUnknown[idx % width]++;
    }
    const cand = comp
      .map((idx) => ({ idx, score: rowUnknown[(idx / width) | 0] + colUnknown[idx % width], tie: rng() }))
      .sort((a, b) => a.score - b.score || a.tie - b.tie);
    const probeLimit = comp.length <= 500 ? cand.length : 64;
    const baseUnknown = countUnknown(grid);
    let bestCell = -1;
    let bestGain = -1;
    let bestOrder = [FILLED, EMPTY];
    let progressed = false;
    const forcedCells = [];
    for (let ci = 0; ci < probeLimit; ci++) {
      if (outOfBudget()) return null;
      const idx = cand[ci].idx;
      const asFilled = probe(puzzle, grid, idx, FILLED);
      if (!asFilled) { forcedCells.push([idx, EMPTY]); continue; }
      const asEmpty = probe(puzzle, grid, idx, EMPTY);
      if (!asEmpty) { forcedCells.push([idx, FILLED]); continue; }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && asFilled[i] !== UNKNOWN && asFilled[i] === asEmpty[i]) {
          forcedCells.push([i, asFilled[i]]);
        }
      }
      const gainF = baseUnknown - countUnknown(asFilled);
      const gainE = baseUnknown - countUnknown(asEmpty);
      const gain = gainF + gainE;
      if (gain > bestGain) {
        bestGain = gain;
        bestCell = idx;
        bestOrder = gainF >= gainE ? [FILLED, EMPTY] : [EMPTY, FILLED];
      }
    }
    if (forcedCells.length > 0) {
      const seedR = new Set();
      const seedC = new Set();
      for (const [idx, v] of forcedCells) {
        if (grid[idx] === UNKNOWN) {
          grid[idx] = v;
          seedR.add((idx / width) | 0);
          seedC.add(idx % width);
        } else if (grid[idx] !== v) return null;
      }
      if (!propagate(puzzle, grid, [...seedR], [...seedC])) return null;
      progressed = true;
    }
    if (progressed) continue;
    if (bestCell === -1) bestCell = cand[0].idx;
    if (++nodesUsed > nodeBudget) return null;
    for (const value of bestOrder) {
      const copy = grid.slice();
      copy[bestCell] = value;
      const y = (bestCell / width) | 0;
      const x = bestCell % width;
      if (!propagate(puzzle, copy, [y], [x])) continue;
      const solved = dfs(puzzle, copy, rng);
      if (solved) return solved;
      if (nodesUsed > nodeBudget || outOfBudget()) return null;
    }
    return null;
  }
}

function solvePuzzle(puzzle, workBudget, seedBase) {
  workDeadline = lineCalls + workBudget;
  for (let restart = 0; restart < 80; restart++) {
    if (outOfBudget()) return null;
    const rng = mulberry32(seedBase + restart * 2654435761);
    nodesUsed = 0;
    nodeBudget = 120 + restart * 120;
    const grid = new Int8Array(puzzle.width * puzzle.height);
    if (!propagate(puzzle, grid, null, null)) return null;
    const solved = dfs(puzzle, grid, rng);
    if (solved) return solved;
  }
  return null;
}

// ---------- main ----------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles = ids.map((id, i) => ({
  id,
  seedBase: 1000 + i * 7919,
  puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));
// Easiest first: every puzzle is worth the same points, so bank the small ones early.
puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height);

// Deterministic per-puzzle work budgets (line-solve calls), calibrated on the practice set:
// solved puzzles there needed <12k calls; hard ones get a bounded, tier-sized budget.
function workBudgetFor(puzzle) {
  const side = Math.max(puzzle.width, puzzle.height);
  if (side <= 30) return 60000;
  if (side <= 50) return 280000;
  return 160000;
}

for (const { id, puzzle, seedBase } of puzzles) {
  const solved = solvePuzzle(puzzle, workBudgetFor(puzzle), seedBase);
  const grid = solved ?? new Int8Array(puzzle.width * puzzle.height);
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    const base = y * puzzle.width;
    for (let x = 0; x < puzzle.width; x++) row += grid[base + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
