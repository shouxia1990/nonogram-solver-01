// Nonogram solver: exact line propagation (forward/backward DP over each
// line's placements), cell probing at the root, and depth-first search that
// branches on a whole line's placements (fewest placements first), falling
// back to a single cell on the most constrained line. Deterministic: every
// limit is a count of line solves, never the wall clock, so two runs on the
// same set write the same bytes. One run answers every instance under
// /input/<id>/puzzle.txt and writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const DEBUG = process.env.MAKEFUN_DEBUG === '1';

type Clue = number[];
type Puzzle = { width: number; height: number; rows: Clue[]; cols: Clue[] };

// ---------------------------------------------------------------- parsing
function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): Clue =>
    !l || l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------- one line, exactly
// Scratch buffers reused by every line solve (line lengths here are <= 70,
// clue lengths <= 35, so fixed caps are ample).
const MAXL = 128;
const MAXK = 64;
const scr = {
  emptyBefore: new Int32Array(MAXL + 1),
  filledBefore: new Int32Array(MAXL + 1),
  fwd: new Uint8Array((MAXK + 1) * (MAXL + 1)),
  bwd: new Uint8Array((MAXK + 1) * (MAXL + 2)),
  canEmpty: new Uint8Array(MAXL),
  fillMark: new Int32Array(MAXL + 1),
};

// Solve one line against its clue: write into `out` every cell all consistent
// placements agree on, leave the rest UNKNOWN. False when no placement fits.
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = scr;
  // Scratch is reused: clear every entry this call reads, including the
  // [0] prefixes and the DP borders the loops below never write.
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  fwd.fill(0, 0, (k + 1) * (L + 1));
  bwd.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j*(L+1)+i]: blocks 0..j-1 fit inside cells [0, i).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok =
          j === 1
            ? fwd[s] === 1
            : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;

  // bwd[j*(L+2)+i]: blocks j..k-1 fit inside cells [i, L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok =
          j === k - 1
            ? bwd[k * W2 + e] === 1
            : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const base = j * W1;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[base + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const ce = canEmpty[c] === 1;
    if (line[c] === UNKNOWN) {
      if (!canFill && !ce) return false;
      out[c] = canFill && ce ? UNKNOWN : canFill ? FILLED : EMPTY;
    } else {
      out[c] = line[c]!;
    }
  }
  return true;
}


// Scratch for propagate (never re-entrant: calls are sequential).
const propScr = {
  rowBuf: new Int8Array(MAXL),
  rowOut: new Int8Array(MAXL),
  colBuf: new Int8Array(MAXL),
  colOut: new Int8Array(MAXL),
};

// ------------------------------------------------------------ propagation
type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';
type State = { work: number };

function propagate(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  st: State,
  dirtyRows?: Uint8Array,
  dirtyCols?: Uint8Array,
): Status {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  // Views sized to the puzzle: solveLine reads line.length, so a buffer
  // longer than the line would add phantom unknown cells.
  const rowBuf = propScr.rowBuf.subarray(0, W);
  const rowOut = propScr.rowOut.subarray(0, W);
  const colBuf = propScr.colBuf.subarray(0, H);
  const colOut = propScr.colOut.subarray(0, H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++st.work > budget) return 'budget';
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++st.work > budget) return 'budget';
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verifyGrid(p, grid) ? 'solved' : 'contradiction';
}

// True when a full grid satisfies every row and column clue.
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const W = p.width;
  for (let y = 0; y < p.height; y++) {
    if (!lineMatches(grid, y * W, W, 1, p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    if (!lineMatches(grid, x, p.height, W, p.cols[x]!)) return false;
  }
  return true;
}

function lineMatches(grid: Int8Array, start: number, len: number, step: number, clue: Clue): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < len; i++) {
    if (grid[start + i * step] === FILLED) {
      run++;
    } else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function trial(
  p: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
  st: State,
): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const W = p.width;
  const H = p.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { grid: g, status: propagate(p, g, budget, st, dr, dc) };
}

// ---------------------------------------------------------------- probing
// At a stuck grid, try every unknown cell both ways (most-constrained
// lines first). A value that contradicts is ruled out; cells both trials
// agree on are fixed. One pass walks all cells, applying each finding as
// it goes, and passes repeat while anything moves.
function probe(p: Puzzle, grid: Int8Array, budget: number, st: State): Status {
  let status = propagate(p, grid, budget, st);
  if (status !== 'stuck') return status;
  const W = p.width;
  const H = p.height;
  for (let moved = true; moved; ) {
    moved = false;
    const order: number[] = [];
    const seen = new Uint8Array(grid.length);
    const lines: { cells: number[]; n: number }[] = [];
    for (let y = 0; y < H; y++) {
      const cells: number[] = [];
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
      if (cells.length) lines.push({ cells, n: cells.length });
    }
    for (let x = 0; x < W; x++) {
      const cells: number[] = [];
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) cells.push(y * W + x);
      if (cells.length) lines.push({ cells, n: cells.length });
    }
    lines.sort((a, b) => a.n - b.n);
    for (const ln of lines) for (const c of ln.cells) if (!seen[c]) { seen[c] = 1; order.push(c); }
    for (const cell of order) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.work >= budget) return 'budget';
      const a = trial(p, grid, cell, FILLED, budget, st);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      if (st.work >= budget) return 'budget';
      const b = trial(p, grid, cell, EMPTY, budget, st);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          status = propagate(p, grid, budget, st);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
      if (st.work >= budget) return 'budget';
    }
  }
  return countUnknown(grid) === 0 ? 'solved' : 'stuck';
}

// ------------------------------------------------------------------ search
// The unknown cell to branch on: the first unknown cell of the line
// with the fewest unknown cells.
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function search(p: Puzzle, grid: Int8Array, budget: number, st: State, depth: number): Int8Array | null {
  let status: Status = probe(p, grid, budget, st);
  // Probing stops at its own sub-cap while budget remains: keep searching.
  if (status === 'budget' && st.work < budget) status = 'stuck';
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    if (st.work >= budget) return null;
    const g = grid.slice();
    g[cell] = v;
    const found = search(p, g, budget, st, depth + 1);
    if (found) return found;
    if (st.work >= budget) return null;
  }
  return null;
}

function puzzleBudget(p: Puzzle): number {
  const cells = p.width * p.height;
  if (cells <= 700) return 8000;
  if (cells <= 1500) return 25000;
  if (cells <= 2600) return 120000;
  return 80000;
}

function solvePuzzle(p: Puzzle): { grid: Int8Array; solved: boolean; work: number } {
  const st: State = { work: 0 };
  const budget = puzzleBudget(p);
  const grid = new Int8Array(p.width * p.height);
  const found = search(p, grid, budget, st, 0);
  if (found) return { grid: found, solved: true, work: st.work };
  const g2 = new Int8Array(p.width * p.height);
  const st2: State = { work: 0 };
  propagate(p, g2, 1000000, st2);
  return { grid: g2, solved: false, work: st.work };
}

// ------------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let puzzle: Puzzle | null = null;
  try {
    puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  } catch {
    puzzle = null;
  }
  mkdirSync(join(O, id), { recursive: true });
  if (!puzzle) {
    writeFileSync(join(O, id, 'solution.txt'), '');
    continue;
  }
  const { grid, solved, work } = solvePuzzle(puzzle);
  if (DEBUG) console.error(`${id}: ${solved ? 'solved' : 'unsolved'} work=${work}`);
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
