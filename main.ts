// Nonogram solver: exact line solving (forward/backward DP over block
// placements) + constraint propagation, full single-cell probing, and
// deterministic depth-first search with a most-constrained-line branch
// choice. All budgets are counted in work units (DP cells processed),
// never by the clock, so two runs on the same set write identical bytes.
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
// defaults /input and /output). Node 22, built-ins only, no network.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Propagation outcomes.
const ST_SOLVED = 0;
const ST_STUCK = 1;
const ST_CONTRA = 2;
const ST_BUDGET = 3;

interface Budget {
  used: number;
  limit: number;
}

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

/** Parse puzzle.txt: "W H", then H row clues, then W column clues ("0" = empty). */
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

class Solver {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private cnt: Int32Array;
  private emptyPref: Int32Array;
  private fillPref: Int32Array;
  private canEmpty: Uint8Array;
  private fillMark: Int32Array;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;

  constructor(maxLen: number, maxBlocks: number) {
    const w = maxLen + 1;
    this.fwd = new Uint8Array((maxBlocks + 1) * w);
    this.bwd = new Uint8Array((maxBlocks + 1) * w);
    this.cnt = new Int32Array((maxBlocks + 1) * w);
    this.emptyPref = new Int32Array(w);
    this.fillPref = new Int32Array(w);
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(w);
    this.rowBuf = new Int8Array(maxLen);
    this.rowOut = new Int8Array(maxLen);
    this.colBuf = new Int8Array(maxLen);
    this.colOut = new Int8Array(maxLen);
  }

  /**
   * The feasibility tables for one line: fwd[j][i] = first j blocks fit
   * in [0, i), bwd[j][i] = blocks j..k-1 fit in [i, L). Also fills the
   * prefix counts of known empty/filled cells. Returns false when no
   * placement of the blocks fits the known cells at all.
   */
  private lineDP(line: Int8Array, L: number, clue: number[]): boolean {
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const ep = this.emptyPref;
    const fp = this.fillPref;
    ep[0] = 0;
    fp[0] = 0;
    for (let i = 0; i < L; i++) {
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
    }
    // fwd[j][i]: first j blocks fit inside [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = fp[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
          ok = 1; // cell i-1 stays empty, blocks already placed
        } else {
          const s = i - len;
          if (s >= 0 && ep[i] - ep[s] === 0) {
            if (j === 1) {
              if (fwd[s] === 1) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              ok = 1; // block j-1 ends at i, separator at s-1
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // bwd[j][i]: blocks j..k-1 fit inside [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W1 + i] = fp[L] - fp[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      bwd[base + L] = 0;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
          ok = 1; // cell i stays empty
        } else {
          const e = i + len;
          if (e <= L && ep[e] - ep[i] === 0) {
            if (j === k - 1) {
              if (bwd[k * W1 + e] === 1) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
              ok = 1; // block j starts at i, separator at e
            }
          }
        }
        bwd[base + i] = ok;
      }
    }
    return true;
  }

  /**
   * Solve one line exactly: `line` (length L) holds UNKNOWN/FILLED/EMPTY
   * cells, `clue` the block lengths. Writes every cell forced by every
   * placement consistent with the clue into `out` (UNKNOWN where the
   * placements disagree). Returns false when no placement fits.
   */
  private lineSolve(line: Int8Array, L: number, clue: number[], out: Int8Array): boolean {
    const k = clue.length;
    const W1 = L + 1;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const ep = this.emptyPref;
    if (!this.lineDP(line, L, clue)) return false;

    // A cell may be empty when some split of the blocks leaves it out.
    // A cell already known filled can never be empty.
    const canEmpty = this.canEmpty;
    for (let i = 0; i < L; i++) {
      if (line[i] === FILLED) {
        canEmpty[i] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + i] === 1 && bwd[j * W1 + i + 1] === 1) {
          e = 1;
          break;
        }
      }
      canEmpty[i] = e;
    }
    // A cell may be filled when some block placement covers it.
    const fillMark = this.fillMark;
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      const next = (j + 1) * W1;
      for (let s = 0; s + len <= L; s++) {
        if (ep[s + len] - ep[s] !== 0) continue;
        let left: boolean;
        if (j === 0) left = fwd[s] === 1;
        else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        let right: boolean;
        if (j === k - 1) right = bwd[k * W1 + e] === 1;
        else right = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let i = 0; i < L; i++) {
      run += fillMark[i];
      const f = run > 0;
      const e = canEmpty[i] === 1;
      if (!f && !e) return false;
      out[i] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /**
   * How many placements of `clue` fit `line` (length L), capped at cap+1.
   * Counting DP over the same recurrence as the feasibility tables.
   */
  private countPlacements(line: Int8Array, L: number, clue: number[], cap: number): number {
    const k = clue.length;
    const W1 = L + 1;
    const cnt = this.cnt;
    const ep = this.emptyPref;
    const fp = this.fillPref;
    ep[0] = 0;
    fp[0] = 0;
    for (let i = 0; i < L; i++) {
      ep[i + 1] = ep[i] + (line[i] === EMPTY ? 1 : 0);
      fp[i + 1] = fp[i] + (line[i] === FILLED ? 1 : 0);
    }
    const LIM = cap + 1;
    for (let i = 0; i <= L; i++) cnt[i] = fp[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      cnt[base] = 0;
      for (let i = 1; i <= L; i++) {
        let n = 0;
        if (line[i - 1] !== FILLED) {
          n = cnt[base + i - 1]!;
          if (n > cap) n = LIM;
        }
        const s = i - len;
        if (s >= 0 && ep[i] - ep[s] === 0) {
          let add = 0;
          if (j === 1) add = cnt[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) add = cnt[prev + s - 1]!;
          n += add;
          if (n > cap) n = LIM;
        }
        cnt[base + i] = n;
      }
    }
    return cnt[k * W1 + L]!;
  }

  /**
   * Enumerate every placement of `clue` that fits `line`, calling `emit`
   * with a full line (blocks FILLED, everything else EMPTY) for each.
   * Call lineDP on the same line first: it fills the bwd table and the
   * prefix counts this uses. At most `limit` placements are emitted.
   */
  private enumPlacements(
    line: Int8Array,
    L: number,
    clue: number[],
    limit: number,
    emit: (placement: Int8Array) => boolean,
  ): void {
    const k = clue.length;
    const bwd = this.bwd;
    const fp = this.fillPref;
    const ep = this.emptyPref;
    const W1 = L + 1;
    const cur = new Int8Array(L).fill(EMPTY);
    let emitted = 0;
    let stop = false;
    const gen = (j: number, lo: number): void => {
      if (stop) return;
      if (j === k) {
        // The tail past the last block was already checked when that
        // block was placed; lo can be L + 1 there, past the prefix array.
        if (lo <= L && fp[L] - fp[lo] !== 0) return;
        emitted++;
        if (emit(cur)) stop = true;
        if (emitted >= limit) stop = true;
        return;
      }
      const len = clue[j]!;
      for (let s = lo; s + len <= L; s++) {
        if (fp[s] - fp[lo] > 0) break; // a filled cell in the gap: no later start works
        if (ep[s + len] - ep[s] !== 0) continue; // block would cover a known empty cell
        const e = s + len;
        if (j === k - 1) {
          if (fp[L] - fp[e] !== 0) continue; // tail must hold no filled cell
        } else if (e >= L || line[e] === FILLED || bwd[(j + 1) * W1 + e + 1] !== 1) {
          continue; // remaining blocks cannot fit past the separator
        }
        for (let t = s; t < e; t++) cur[t] = FILLED;
        gen(j + 1, e + 1);
        for (let t = s; t < e; t++) cur[t] = EMPTY;
        if (stop) return;
      }
    };
    gen(0, 0);
  }

  /** Whether a fully decided grid satisfies every clue. */
  private verify(grid: Int8Array, W: number, H: number, rows: number[][], cols: number[][]): boolean {
    for (let y = 0; y < H; y++) {
      if (!this.lineMatches(grid, y * W, 1, W, rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!this.lineMatches(grid, x, W, H, cols[x]!)) return false;
    }
    return true;
  }

  private lineMatches(grid: Int8Array, start: number, step: number, len: number, clue: number[]): boolean {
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

  /**
   * Line solving to a fixed point, mutating `grid`. Only lines flagged in
   * dirtyR/dirtyC are (re)solved; newly decided cells flag the crossing
   * line dirty. Counts each line solve's DP cells against `budget`.
   */
  private propagate(
    grid: Int8Array,
    W: number,
    H: number,
    rows: number[][],
    cols: number[][],
    dirtyR: Uint8Array,
    dirtyC: Uint8Array,
    budget: Budget,
  ): number {
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (dirtyR[y] !== 1) continue;
        dirtyR[y] = 0;
        let unk = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) {
          const v = grid[base + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        budget.used += (rows[y]!.length + 1) * (W + 1);
        if (budget.used > budget.limit) return ST_BUDGET;
        if (!this.lineSolve(this.rowBuf, W, rows[y]!, this.rowOut)) return ST_CONTRA;
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[base + x] = this.rowOut[x]!;
            dirtyC[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (dirtyC[x] !== 1) continue;
        dirtyC[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        budget.used += (cols[x]!.length + 1) * (H + 1);
        if (budget.used > budget.limit) return ST_BUDGET;
        if (!this.lineSolve(this.colBuf, H, cols[x]!, this.colOut)) return ST_CONTRA;
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            dirtyR[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) return ST_STUCK;
    }
    return this.verify(grid, W, H, rows, cols) ? ST_SOLVED : ST_CONTRA;
  }

  /**
   * Full probing: every unknown cell is tried both ways (with propagation);
   * a value that contradicts is ruled out, cells both trials agree on are
   * set. Repeats until a full pass moves nothing. Mutates `grid`.
   */
  private probe(
    grid: Int8Array,
    W: number,
    H: number,
    rows: number[][],
    cols: number[][],
    budget: Budget,
  ): number {
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    const dr2 = new Uint8Array(H);
    const dc2 = new Uint8Array(W);
    for (let pass = 0; pass < 10; pass++) {
      let moved = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (budget.used > budget.limit) return ST_BUDGET;
        const y = (cell / W) | 0;
        const x = cell % W;
        const gF = grid.slice();
        gF[cell] = FILLED;
        dr.fill(0);
        dc.fill(0);
        dr[y] = 1;
        dc[x] = 1;
        const sF = this.propagate(gF, W, H, rows, cols, dr, dc, budget);
        if (sF === ST_SOLVED) {
          grid.set(gF);
          return ST_SOLVED;
        }
        const gE = grid.slice();
        gE[cell] = EMPTY;
        dr.fill(0);
        dc.fill(0);
        dr[y] = 1;
        dc[x] = 1;
        const sE = this.propagate(gE, W, H, rows, cols, dr, dc, budget);
        if (sE === ST_SOLVED) {
          grid.set(gE);
          return ST_SOLVED;
        }
        if (sF === ST_CONTRA && sE === ST_CONTRA) return ST_CONTRA;
        if (sF === ST_BUDGET || sE === ST_BUDGET) return ST_BUDGET;
        if (sF === ST_CONTRA) {
          grid.set(gE);
          moved = true;
        } else if (sE === ST_CONTRA) {
          grid.set(gF);
          moved = true;
        } else {
          // Both trials stuck: keep the cells they agree on.
          dr2.fill(0);
          dc2.fill(0);
          let any = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
              grid[i] = gF[i]!;
              dr2[(i / W) | 0] = 1;
              dc2[i % W] = 1;
              any = true;
            }
          }
          if (any) {
            moved = true;
            const s = this.propagate(grid, W, H, rows, cols, dr2, dc2, budget);
            if (s === ST_SOLVED) return ST_SOLVED;
            if (s !== ST_STUCK) return s;
          }
        }
      }
      if (!moved) break;
    }
    return ST_STUCK;
  }

  /**
   * The line (row or column) with the fewest consistent placements, when
   * that number is small enough to branch over: {isRow, index, placements}.
   * Null when every line still has many placements. Placement counting is
   * charged to the budget like a line solve.
   */
  private chooseLineBranch(
    grid: Int8Array,
    W: number,
    H: number,
    rows: number[][],
    cols: number[][],
    budget: Budget,
  ): { isRow: boolean; index: number; placements: Int8Array[] } | null {
    const CAP = 96;
    let bestCount = CAP + 1;
    let bestIsRow = true;
    let bestIndex = -1;
    for (let y = 0; y < H; y++) {
      let unk = 0;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        const v = grid[base + x]!;
        this.rowBuf[x] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      budget.used += (rows[y]!.length + 1) * (W + 1);
      if (budget.used > budget.limit) return null;
      const c = this.countPlacements(this.rowBuf, W, rows[y]!, CAP);
      if (c < bestCount) {
        bestCount = c;
        bestIsRow = true;
        bestIndex = y;
        if (c <= 1) break;
      }
    }
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) {
        const v = grid[y * W + x]!;
        this.colBuf[y] = v;
        if (v === UNKNOWN) unk++;
      }
      if (unk === 0) continue;
      budget.used += (cols[x]!.length + 1) * (H + 1);
      if (budget.used > budget.limit) return null;
      const c = this.countPlacements(this.colBuf, H, cols[x]!, CAP);
      if (c < bestCount) {
        bestCount = c;
        bestIsRow = false;
        bestIndex = x;
        if (c <= 1) break;
      }
    }
    if (bestIndex < 0 || bestCount > CAP) return null;
    // Enumerate that line's placements (lineDP fills the tables first).
    const placements: Int8Array[] = [];
    if (bestIsRow) {
      const y = bestIndex;
      const base = y * W;
      for (let x = 0; x < W; x++) this.rowBuf[x] = grid[base + x]!;
      if (!this.lineDP(this.rowBuf, W, rows[y]!)) return null;
      this.enumPlacements(this.rowBuf, W, rows[y]!, CAP, (pl) => {
        placements.push(pl.slice());
        return false;
      });
    } else {
      const x = bestIndex;
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x]!;
      if (!this.lineDP(this.colBuf, H, cols[x]!)) return null;
      this.enumPlacements(this.colBuf, H, cols[x]!, CAP, (pl) => {
        placements.push(pl.slice());
        return false;
      });
    }
    if (placements.length === 0) return null;
    return { isRow: bestIsRow, index: bestIndex, placements };
  }

  /** The unknown cell to branch on: first unknown cell of the line (row or column) with fewest unknowns. */
  private branchCell(grid: Int8Array, W: number, H: number): number {
    let best = -1;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      const base = y * W;
      for (let x = 0; x < W; x++) {
        if (grid[base + x] === UNKNOWN) {
          n++;
          if (first < 0) first = base + x;
        }
      }
      if (n > 0 && n < bestN) {
        bestN = n;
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
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    return best;
  }

  /**
   * Depth-first search. `grid` is propagated in place at this node; child
   * branches work on copies, so on failure `grid` still holds this node's
   * propagated (best-effort) state. Returns a solved grid or null.
   */
  private dfs(
    grid: Int8Array,
    W: number,
    H: number,
    rows: number[][],
    cols: number[][],
    budget: Budget,
    depth: number,
    dirtyR: Uint8Array,
    dirtyC: Uint8Array,
  ): Int8Array | null {
    this.nodes++;
    const s = this.propagate(grid, W, H, rows, cols, dirtyR, dirtyC, budget);
    if (s === ST_SOLVED) return grid;
    if (s !== ST_STUCK) return null;
    if (depth === 0) {
      // Probing is decisive on small and medium puzzles and nearly useless
      // on large ones, so it gets its own small sub-budget: running out of
      // it just means continuing to the search with the probed grid.
      const probeCap = W * H <= 900 ? 8_000_000 : W * H <= 2500 ? 60_000_000 : 3_000_000;
      const probeBudget: Budget = { used: 0, limit: Math.min(probeCap, budget.limit - budget.used) };
      const p = this.probe(grid, W, H, rows, cols, probeBudget);
      budget.used += probeBudget.used;
      if (p === ST_SOLVED) return grid;
      if (p === ST_CONTRA) return null;
      // ST_STUCK or ST_BUDGET: continue to the search.
    }
    // Branch on a whole line when one has few placements left: each child
    // decides an entire line at once, which propagates far more than a
    // single cell. Only near the root, where cell branching is weakest.
    if (depth <= 1) {
      const br = this.chooseLineBranch(grid, W, H, rows, cols, budget);
      if (budget.used > budget.limit) return null;
      if (br !== null) {
        for (const pl of br.placements) {
          const g = grid.slice();
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          if (br.isRow) {
            const y = br.index;
            const base = y * W;
            for (let x = 0; x < W; x++) {
              if (g[base + x] === UNKNOWN) {
                g[base + x] = pl[x]!;
                dc[x] = 1;
              }
            }
          } else {
            const x = br.index;
            for (let y = 0; y < H; y++) {
              if (g[y * W + x] === UNKNOWN) {
                g[y * W + x] = pl[y]!;
                dr[y] = 1;
              }
            }
          }
          const r = this.dfs(g, W, H, rows, cols, budget, depth + 1, dr, dc);
          if (r !== null) return r;
          if (budget.used > budget.limit) return null;
        }
        return null;
      }
    }
    const cell = this.branchCell(grid, W, H);
    if (cell < 0) return null;
    // Planted density is above one half, so try filled first.
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      // Only the branch cell's row and column can change next: the
      // parent already propagated everything else to a fixed point.
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(cell / W) | 0] = 1;
      dc[cell % W] = 1;
      const r = this.dfs(g, W, H, rows, cols, budget, depth + 1, dr, dc);
      if (r !== null) return r;
      if (budget.used > budget.limit) return null;
    }
    return null;
  }

  /** Solve one puzzle; returns the grid (solved, or best effort when the budget runs out). */
  solve(p: Puzzle, budget: Budget): Int8Array {
    const W = p.width;
    const H = p.height;
    const grid = new Int8Array(W * H);
    if (W * H > 2500) {
      // Large puzzles: propagation is too weak for the search to finish
      // them, so propagate once and run the local search over row
      // placements instead.
      const dr = new Uint8Array(H).fill(1);
      const dc = new Uint8Array(W).fill(1);
      const s = this.propagate(grid, W, H, p.rows, p.cols, dr, dc, budget);
      if (s === ST_SOLVED) return grid;
      const ls = new LocalSearch(p, grid, 0x9e3779b9 ^ (W * 131 + H * 17));
      // Keep 40M units in reserve for the repair attempts below.
      const moveBudget = Math.max(0, Math.floor((budget.limit - budget.used - 40_000_000) / 12000));
      const best = ls.run(moveBudget, budget);
      if (this.verify(best, W, H, p.rows, p.cols)) return best;
      // Large-neighbourhood repair: un-decide whole rows holding the most
      // column errors, then let the exact search refill them against the
      // mostly-decided grid. A few attempts with different row sets.
      for (let attempt = 0; attempt < 4; attempt++) {
        const attemptBudget: Budget = { used: 0, limit: 10_000_000 };
        if (budget.used + attemptBudget.limit > budget.limit) break;
        const partial = ls.destroyRows(best, 12 + attempt * 4, attempt);
        const solved = this.dfs(
          partial,
          W,
          H,
          p.rows,
          p.cols,
          attemptBudget,
          0,
          new Uint8Array(H).fill(1),
          new Uint8Array(W).fill(1),
        );
        budget.used += attemptBudget.used;
        if (solved !== null) return solved;
      }
      return best;
    }
    const solved = this.dfs(grid, W, H, p.rows, p.cols, budget, 0, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
    // dfs solves in a copy when it branches; keep that grid, else the
    // root grid's propagated best effort.
    return solved ?? grid;
  }
}

/** Work budget (DP cells) for one puzzle, by its size. Large puzzles get a
 *  capped search budget: propagation there is weak and the local search
 *  cannot finish them, so the work is better spent staying inside the wall. */
function puzzleLimit(W: number, H: number): number {
  const cells = W * H;
  if (cells <= 900) return 120_000_000;
  if (cells <= 2500) return 150_000_000;
  return 100_000_000;
}

/** Deterministic 32-bit PRNG (xorshift): fixed seeds only, never the clock. */
class Rng {
  private a: number;
  constructor(seed: number) {
    this.a = seed >>> 0 || 0x9e3779b9;
  }
  next(): number {
    let a = this.a;
    a ^= a << 13;
    a ^= a >>> 17;
    a ^= a << 5;
    this.a = a >>> 0;
    return this.a / 4294967296;
  }
  int(n: number): number {
    return (this.next() * n) | 0;
  }
}

/**
 * Min-conflicts local search over row placements. Every row always holds a
 * placement satisfying its clue, so only the columns can be wrong; the cost
 * of a column is the distance between its actual block list and its clue,
 * and a move re-picks one row's placement with a single cell forced to a
 * new value, keeping the row as close as possible to where it was.
 */
class LocalSearch {
  private W: number;
  private H: number;
  private rows: number[][];
  private cols: number[][];
  private grid: Int8Array[];
  private colD: Float64Array;
  private total: number;
  private rng: Rng;
  private fwdR: Float64Array;
  private prefF: Float64Array;
  private prefE: Float64Array;
  private costF: Float64Array;
  private costE: Float64Array;
  private colBuf: Int8Array;

  constructor(p: Puzzle, partial: Int8Array, seed: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.rng = new Rng(seed);
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 0;
    for (const c of [...p.rows, ...p.cols]) maxBlocks = Math.max(maxBlocks, c.length);
    this.fwdR = new Float64Array((maxBlocks + 1) * (maxLen + 1));
    this.prefF = new Float64Array(maxLen + 1);
    this.prefE = new Float64Array(maxLen + 1);
    this.costF = new Float64Array(maxLen);
    this.costE = new Float64Array(maxLen);
    this.colBuf = new Int8Array(p.height);
    // Start from the propagated grid: each row re-picked as the placement
    // closest to all-empty that keeps the propagated cells.
    this.grid = [];
    for (let y = 0; y < p.height; y++) {
      const forced = new Int8Array(p.width).fill(-1);
      const target = new Int8Array(p.width);
      for (let x = 0; x < p.width; x++) {
        const v = partial[y * p.width + x]!;
        if (v !== UNKNOWN) forced[x] = v === FILLED ? 1 : 0;
      }
      const pl = this.repair(y, target, forced) ?? this.repair(y, target, new Int8Array(p.width).fill(-1))!;
      this.grid.push(pl);
    }
    this.colD = new Float64Array(p.width);
    this.total = 0;
    for (let x = 0; x < p.width; x++) {
      this.colD[x] = this.columnDist(x);
      this.total += this.colD[x]!;
    }
  }

  /** Distance between a column's actual block list and its clue. */
  private columnDist(x: number): number {
    return LocalSearch.columnDistOf(this.grid, this.H, x, this.cols[x]!);
  }

  private static columnDistOf(grid: Int8Array[], H: number, x: number, clue: number[]): number {
    const actual: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y]![x] === 1) run++;
      else if (run > 0) {
        actual.push(run);
        run = 0;
      }
    }
    if (run > 0) actual.push(run);
    let d = 100 * Math.abs(actual.length - clue.length);
    const n = Math.max(actual.length, clue.length);
    for (let i = 0; i < n; i++) d += Math.abs((actual[i] ?? 0) - (clue[i] ?? 0));
    return d;
  }

  /** Distance of one column of a flat grid (FILLED/EMPTY values) to its clue. */
  static flatColumnDist(flat: Int8Array, W: number, H: number, x: number, clue: number[]): number {
    const actual: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (flat[y * W + x] === FILLED) run++;
      else if (run > 0) {
        actual.push(run);
        run = 0;
      }
    }
    if (run > 0) actual.push(run);
    let d = 100 * Math.abs(actual.length - clue.length);
    const n = Math.max(actual.length, clue.length);
    for (let i = 0; i < n; i++) d += Math.abs((actual[i] ?? 0) - (clue[i] ?? 0));
    return d;
  }

  /** Distance of column x if cell (y, x) were flipped to `value`. */
  private columnDistFlip(x: number, y: number, value: number): number {
    for (let r = 0; r < this.H; r++) this.colBuf[r] = this.grid[r]![x]!;
    this.colBuf[y] = value;
    const clue = this.cols[x]!;
    const actual: number[] = [];
    let run = 0;
    for (let r = 0; r < this.H; r++) {
      if (this.colBuf[r] === 1) run++;
      else if (run > 0) {
        actual.push(run);
        run = 0;
      }
    }
    if (run > 0) actual.push(run);
    let d = 100 * Math.abs(actual.length - clue.length);
    const n = Math.max(actual.length, clue.length);
    for (let i = 0; i < n; i++) d += Math.abs((actual[i] ?? 0) - (clue[i] ?? 0));
    return d;
  }

  /**
   * The placement of `clue` (length L) closest to `target`, with the cells
   * `forced` (an array of -1 free / 0 empty / 1 filled) fixed. Closeness
   * is weighted: flipping cell i costs `weights[i]` (1 when weights is
   * null). Min-plus DP over the blocks; null when no placement respects
   * `forced`.
   */
  private repairLine(
    clue: number[],
    L: number,
    target: Int8Array,
    forced: Int8Array,
    weights: Float64Array | null = null,
  ): Int8Array | null {
    const k = clue.length;
    const INF = 1e9;
    const costF = this.costF;
    const costE = this.costE;
    for (let i = 0; i < L; i++) {
      const w = weights === null ? 1 : weights[i]!;
      costF[i] = forced[i] === 0 ? INF : target[i] === 1 ? 0 : w;
      costE[i] = forced[i] === 1 ? INF : target[i] === 0 ? 0 : w;
    }
    const prefF = this.prefF;
    const prefE = this.prefE;
    prefF[0] = 0;
    prefE[0] = 0;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i]! + costF[i]!;
      prefE[i + 1] = prefE[i]! + costE[i]!;
    }
    const W1 = L + 1;
    const fwd = this.fwdR;
    for (let i = 0; i <= L; i++) fwd[i] = prefE[i]!;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = INF;
      for (let i = 1; i <= L; i++) {
        // Cell i-1 stays empty.
        let v = fwd[base + i - 1]! + costE[i - 1]!;
        // Or block j-1 ends at i: its start is fixed at s = i - len.
        const s = i - len;
        if (s >= 0) {
          const left = j === 1 ? fwd[s]! : s >= 1 ? fwd[prev + s - 1]! + costE[s - 1]! : INF;
          const cand = left + (prefF[i]! - prefF[s]!);
          if (cand < v) v = cand;
        }
        fwd[base + i] = v;
      }
    }
    if (fwd[k * W1 + L]! >= INF / 2) return null;
    // Backtrack the cheapest placement.
    const out = new Int8Array(L);
    let i = L;
    let j = k;
    while (j > 0) {
      if (i <= 0 || fwd[j * W1 + i]! >= INF / 2) return null;
      const base = j * W1;
      const len = clue[j - 1]!;
      if (fwd[base + i]! === fwd[base + i - 1]! + costE[i - 1]!) {
        out[i - 1] = 0;
        i--;
        continue;
      }
      // A block ends at i; its start is s = i - len.
      const s = i - len;
      if (s < 0) return null;
      for (let t = s; t < i; t++) out[t] = 1;
      if (j > 1) {
        out[s - 1] = 0;
        i = s - 1;
      } else {
        i = s;
      }
      j--;
    }
    return out;
  }

  /** The placement of row y's clue closest to `target`, with `forced` fixed. */
  private repair(y: number, target: Int8Array, forced: Int8Array, weights: Float64Array | null = null): Int8Array | null {
    return this.repairLine(this.rows[y]!, this.W, target, forced, weights);
  }

  /** Flip costs for row cells from the columns' current distances: cells in nearly-satisfied columns are dear. */
  private rowWeights(): Float64Array {
    const w = new Float64Array(this.W);
    for (let x = 0; x < this.W; x++) w[x] = 1 + 100 / (1 + this.colD[x]!);
    return w;
  }

  /**
   * A partial grid with whole rows un-decided: the rows holding the most
   * cells where the columns' nearest valid placements disagree with the
   * grid. Kept rows stay valid placements; destroyed rows are free for
   * the exact search to refill. `attempt` slides the selection window.
   */
  destroyRows(flat: Int8Array, k: number, attempt: number): Int8Array {
    const W = this.W;
    const H = this.H;
    const wrong = new Int32Array(H);
    const target = new Int8Array(H);
    const forced = new Int8Array(H).fill(-1);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) target[y] = flat[y * W + x] === FILLED ? 1 : 0;
      const pl = this.repairLine(this.cols[x]!, H, target, forced);
      if (pl === null) continue;
      for (let y = 0; y < H; y++) if (pl[y] !== target[y]) wrong[y]++;
    }
    const order = Array.from({ length: H }, (_, i) => i).sort((a, b) => wrong[b]! - wrong[a]! || a - b);
    const partial = flat.slice();
    const kk = Math.min(k, H);
    for (let t = 0; t < kk; t++) {
      const y = order[(attempt * 5 + t) % H]!;
      for (let x = 0; x < W; x++) partial[y * W + x] = UNKNOWN;
    }
    return partial;
  }

  /** The grid as one flat array (rows of FILLED/EMPTY values). */
  flat(): Int8Array {
    const g = new Int8Array(this.W * this.H);
    for (let y = 0; y < this.H; y++) {
      const row = this.grid[y]!;
      for (let x = 0; x < this.W; x++) g[y * this.W + x] = row[x] === 1 ? FILLED : EMPTY;
    }
    return g;
  }

  /**
   * Fix one column coherently: re-pick every row where the column's
   * nearest valid placement disagrees, forcing that cell to the
   * placement's value. Accepts only when the total cost drops (the column
   * itself ends exactly satisfied). Restores everything on failure.
   */
  private tryColumnFix(c: number): boolean {
    const target = new Int8Array(this.H);
    for (let y = 0; y < this.H; y++) target[y] = this.grid[y]![c]!;
    const pl = this.repairLine(this.cols[c]!, this.H, target, new Int8Array(this.H).fill(-1));
    if (pl === null) return false;
    const rowsToFix: number[] = [];
    for (let y = 0; y < this.H; y++) if (pl[y] !== target[y]) rowsToFix.push(y);
    if (rowsToFix.length === 0) return false;
    const savedRows = new Map<number, Int8Array>();
    const savedColD = this.colD.slice();
    const savedTotal = this.total;
    const weights = this.rowWeights();
    for (const y of rowsToFix) {
      savedRows.set(y, this.grid[y]!);
      const forced = new Int8Array(this.W).fill(-1);
      forced[c] = pl[y]!;
      const np = this.repair(y, this.grid[y]!, forced, weights);
      if (np === null) {
        for (const [ry, row] of savedRows) this.grid[ry] = row;
        this.colD.set(savedColD);
        this.total = savedTotal;
        return false;
      }
      const changed: number[] = [];
      for (let x = 0; x < this.W; x++) if (np[x] !== this.grid[y]![x]) changed.push(x);
      this.applyMove(y, np, changed);
    }
    if (this.total < savedTotal) return true;
    for (const [y, row] of savedRows) this.grid[y] = row;
    this.colD.set(savedColD);
    this.total = savedTotal;
    return false;
  }

  /**
   * Run the search for at most `moveBudget` moves. Returns the solved flat
   * grid, or the best grid seen (lowest cost) when the budget runs out.
   * `work` is charged ~12,000 units a move against the caller's budget.
   */
  run(moveBudget: number, work: Budget): Int8Array {
    let bestTotal = this.total;
    let bestFlat = this.flat();
    let sinceImprove = 0;
    for (let move = 0; move < moveBudget; move++) {
      if (this.total === 0) return this.flat();
      if (work.used > work.limit) break;
      work.used += 12000;
      let moved = false;
      // Endgame: fix whole columns coherently, worst first.
      if (this.total < 3000) {
        let c = -1;
        let worst = 0;
        for (let x = 0; x < this.W; x++) {
          if (this.colD[x]! > worst) {
            worst = this.colD[x]!;
            c = x;
          }
        }
        if (c >= 0) moved = this.tryColumnFix(c);
      }
      if (!moved) {
        // Worst column first.
        let c = -1;
        let worst = 0;
        for (let x = 0; x < this.W; x++) {
          if (this.colD[x]! > worst) {
            worst = this.colD[x]!;
            c = x;
          }
        }
        if (c < 0) return this.flat();
        // Candidate rows: flipping (y, c) improves this column's distance.
        const cands: { y: number; gain: number }[] = [];
        for (let y = 0; y < this.H; y++) {
          const cur = this.grid[y]![c]!;
          const flipped = this.columnDistFlip(c, y, 1 - cur);
          const gain = this.colD[c]! - flipped;
          if (gain > 0) cands.push({ y, gain });
        }
        cands.sort((a, b) => b.gain - a.gain || a.y - b.y);
        let bestDelta = Infinity;
        let bestRow = -1;
        let bestPlacement: Int8Array | null = null;
        let bestChanged: number[] = [];
        const tried = Math.min(6, cands.length);
        const weights = this.rowWeights();
        for (let t = 0; t < tried; t++) {
          const y = cands[t]!.y;
          const cur = this.grid[y]![c]!;
          const forced = new Int8Array(this.W).fill(-1);
          forced[c] = 1 - cur;
          const np = this.repair(y, this.grid[y]!, forced, weights);
          if (np === null) continue;
          // Full cost delta over the columns this row changes.
          let delta = 0;
          const changed: number[] = [];
          for (let x = 0; x < this.W; x++) {
            if (np[x] !== this.grid[y]![x]) {
              changed.push(x);
              delta += this.columnDistFlip(x, y, np[x]!) - this.colD[x]!;
            }
          }
          if (delta < bestDelta) {
            bestDelta = delta;
            bestRow = y;
            bestPlacement = np;
            bestChanged = changed;
          }
        }
        if (bestPlacement !== null && bestDelta <= 0) {
          this.applyMove(bestRow, bestPlacement, bestChanged);
          moved = true;
        } else {
          // Random escape: resample a row in a bad column.
          const bad: number[] = [];
          for (let x = 0; x < this.W; x++) if (this.colD[x]! > 0) bad.push(x);
          const bc = bad[this.rng.int(bad.length)]!;
          const y = this.rng.int(this.H);
          const target = new Int8Array(this.W);
          for (let x = 0; x < this.W; x++) target[x] = this.rng.next() < 0.5 ? 1 : 0;
          const forced = new Int8Array(this.W).fill(-1);
          forced[bc] = this.rng.next() < 0.5 ? 1 : 0;
          const np = this.repair(y, target, forced);
          if (np !== null) {
            const changed: number[] = [];
            for (let x = 0; x < this.W; x++) if (np[x] !== this.grid[y]![x]) changed.push(x);
            this.applyMove(y, np, changed);
          }
          moved = true;
        }
      }
      if (this.total < bestTotal) {
        bestTotal = this.total;
        bestFlat = this.flat();
        sinceImprove = 0;
      } else {
        sinceImprove++;
      }
      // Stuck for a long while: jump back to the best grid seen, perturbed.
      if (sinceImprove > 1500) {
        this.restore(bestFlat);
        for (let n = 0; n < 8; n++) {
          const y = this.rng.int(this.H);
          const target = new Int8Array(this.W);
          for (let x = 0; x < this.W; x++) target[x] = this.rng.next() < 0.5 ? 1 : 0;
          const np = this.repair(y, target, new Int8Array(this.W).fill(-1));
          if (np !== null) {
            const changed: number[] = [];
            for (let x = 0; x < this.W; x++) if (np[x] !== this.grid[y]![x]) changed.push(x);
            this.applyMove(y, np, changed);
          }
        }
        sinceImprove = 0;
      }
    }
    return this.total === 0 ? this.flat() : bestFlat;
  }

  private applyMove(y: number, placement: Int8Array, changed: number[]): void {
    // Recompute the distances of the changed columns, then swap the row in.
    for (const x of changed) {
      this.total -= this.colD[x]!;
      this.colD[x] = this.columnDistFlip(x, y, placement[x]!);
      this.total += this.colD[x]!;
    }
    this.grid[y] = placement;
  }

  private restore(flat: Int8Array): void {
    for (let y = 0; y < this.H; y++) {
      const row = new Int8Array(this.W);
      for (let x = 0; x < this.W; x++) row[x] = flat[y * this.W + x] === FILLED ? 1 : 0;
      this.grid[y] = row;
    }
    this.total = 0;
    for (let x = 0; x < this.W; x++) {
      this.colD[x] = this.columnDist(x);
      this.total += this.colD[x]!;
    }
  }
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  // One solver for the whole run: scratch buffers sized to the largest line.
  let maxLen = 0;
  let maxBlocks = 0;
  const puzzles: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    puzzles.push({ id, p });
    maxLen = Math.max(maxLen, p.width, p.height);
    for (const c of [...p.rows, ...p.cols]) maxBlocks = Math.max(maxBlocks, c.length);
  }
  const solver = new Solver(maxLen, maxBlocks);
  // Global work budget shared by the set; each puzzle also has its own cap
  // so one hard puzzle cannot starve the rest.
  const globalBudget: Budget = { used: 0, limit: 1_500_000_000 };
  for (let i = 0; i < puzzles.length; i++) {
    const { id, p } = puzzles[i]!;
    const remaining = puzzles.length - i - 1;
    // Keep a small reserve so later puzzles can at least line-solve.
    const reserve = remaining * 2_000_000;
    const cap = Math.min(puzzleLimit(p.width, p.height), Math.max(2_000_000, globalBudget.limit - globalBudget.used - reserve));
    const budget: Budget = { used: 0, limit: cap };
    let grid: Int8Array;
    try {
      grid = solver.solve(p, budget);
    } catch {
      grid = new Int8Array(p.width * p.height);
    }
    globalBudget.used += budget.used;
    const W = p.width;
    const lines: string[] = [];
    for (let y = 0; y < p.height; y++) {
      let s = '';
      for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
      lines.push(s);
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
