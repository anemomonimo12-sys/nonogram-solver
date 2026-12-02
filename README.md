# Nonogram solver

A single-file nonogram solver (`main.ts`, Node 22, no dependencies) that
answers a whole set of 10 puzzles in one run, well inside the 60-second
wall, deterministically.

## How it works

- **Exact line solving.** Each row and column is solved by a forward/backward
  dynamic program over its block placements, writing every cell all
  consistent placements agree on. Lines are re-solved to a fixed point with
  dirty-line tracking.
- **Full probing.** Every undecided cell is tried both ways (with
  propagation); a value that contradicts is ruled out, and cells both trials
  agree on are kept.
- **Depth-first search.** Branches on the first undecided cell of the most
  constrained line (filled first), and on a whole line's placements when a
  line has few consistent placements left (counted by a capped DP,
  enumerated exactly).
- **Min-conflicts local search (large puzzles).** For 60–70-cell puzzles,
  where line solving leaves almost everything undecided, the solver switches
  to searching over row placements: every row always satisfies its clue, the
  cost is the distance between each column's actual blocks and its clue, and
  moves re-pick one row via a minimum-cost placement repair (min-plus DP)
  with one cell forced. A coherent column-fix move repairs every row a bad
  column disagrees with at once. A large-neighbourhood step then tries to
  refill the most error-prone rows with the exact search.
- **Deterministic budgets.** All work is counted in DP cells processed and
  moves made, never by the clock — no `Date`, no `performance.now`, no
  randomness except a fixed-seed PRNG — so two runs write identical bytes.

## Results (practice set)

6 of 10 puzzles solved (score 600,000) in ~5 s on this machine; the house
baseline line-guess 1.0.0 scores 200,000 on the same set. The four 60–70
puzzles are answered in valid format with all rows satisfied but columns
still short — random planted grids at that size leave line solving almost
nothing to work with, and the search cannot finish them in budget.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `/input/<id>/puzzle.txt` (or `MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `MAKEFUN_OUTPUT_DIR`), one per puzzle.
