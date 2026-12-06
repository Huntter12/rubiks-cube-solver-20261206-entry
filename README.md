# Kociemba Two-Phase Rubik's Cube Solver

An own-from-first-principles implementation of Herbert Kociemba's two-phase
algorithm, written in plain JavaScript (in a `.ts` file, Node type-stripping),
built for make.fun's `rubiks-cube-solver-01-run-20261206` ($150, 50 paid).

## How it runs

```
node main.ts
```

Reads every instance directory under `$MAKEFUN_INPUT_DIR` (default `/input`),
each holding a `cube.txt` (54-letter facelet string, Kociemba order U,R,F,D,L,B),
and writes `$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (moves space-separated,
e.g. `R U' F2 ...`). One run answers all 10 cubes in ~11 s of the 60 s wall
budget. No network, no clock, no randomness: the search is budgeted by
**node counts only**, so two executions write byte-identical output.

## Algorithm

- **Cubie model** (`cp/co/ep/eo`); 18 moves composed from the 6 basic face
  turns. Facelet-to-cubie conversion from the documented net layout.
- **Coordinates**: phase 1 — corner twist (2187), edge flip (2048), UD-slice
  edge positions (495); phase 2 — corner permutation (40320), U/D-edge
  permutation (40320), slice-edge permutation (24).
- **Tables built at runtime** (~1.3 s, nothing stored): per-coordinate move
  tables (decode → apply move → encode) and BFS pruning tables, including
  the joint tables (twist,flip), (twist,slice) and (flip,slice) — the
  min2phase-style triple that makes the phase-1 heuristic strong enough to
  enumerate phase-1 solutions of length ≤ 12 cheaply and completely.
- **Search**: two-phase IDA*, two passes per phase-1 depth level. Pass 1
  enumerates every phase-1 solution of that length (heuristic-pruned DFS) and
  keeps the ones whose phase-2 heuristic still allows beating the best total
  found. Pass 2 runs phase-2 IDA* (shortest completion, iterative deepening
  from the heuristic) on the most promising candidates first, each call
  node-capped so a bad candidate is abandoned cheaply. Every candidate
  solution is verified by replay on the cube before it is trusted.
- **Diversification**: all 24 whole-cube rotations × {cube, inverse cube} =
  48 variants, searched in a fixed order (the 3 axis rotations × inverse
  first); the shortest verified solution across all variants wins.
- **Budgets**: one shared 450M-node pool for the set with rollover — a cube
  that finishes early leaves its nodes to the harder cubes still to come.
  Each cube stops as soon as a 17-move solution is found.

## Safety (the 20261129 lesson)

The previous run's solver was rejected on final-window data, so this one is
built to complete on unseen cubes no matter what:

- hard per-cube node budgets (never the wall clock) — worst case ~20 s
  for a 10-cube set, far inside the 60 s limit even on a slower grader;
- a first-solution fallback (phase-1 depth ≤ 13 + first phase-2 completion,
  always solvable) if the main search ever finds nothing;
- defensive input handling: a malformed `cube.txt` still gets a valid
  (empty) answer, a missing input directory still answers the standard ids,
  and the process never crashes or hangs — every cube is answered.

## Measured results (local, kit checker)

| set | mean length | score / 1,000,000 | wall |
| --- | --- | --- | --- |
| practice set (kit) | 19.4 | **697,298** | 11.3 s |
| random 10-cube set, seed 777 | 19.1 | 698,283 | ~10 s |
| random 10-cube set, seed 999 | 19.5 | 649,895 | ~10 s |

Practice-set solutions by cube: 19, 20, 20, 20, 19, 20, 20, 19, 19, 16
moves (par 16, 14, 15, 14, 16, 14, 16, 15, 15, 15). House baseline
two-phase 1.0.0 scores 585,405 on the same set.

Design notes from tuning (all measured, not assumed):

- Joint (twist,slice)/(flip,slice) tables: +33k over (twist,flip) alone.
- 48 rotation/inverse variants vs 6: no further gain once the joint tables
  are in (the first 6 variants already find the best totals).
- Phase-1 depth 13: fully explored with a 2B-node budget it adds only
  +5.7k on the practice set — not worth the wall-time risk, so depth stays 12.

## How to test

```sh
# practice set from the kit (needs the kit unpacked at ../kit)
MAKEFUN_INPUT_DIR=../kit/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
MAKEFUN_OUTPUT_DIR=out MAKEFUN_REFERENCE_DIR=../kit/practice/reference \
  MAKEFUN_SCORES_DIR=scores node ../kit/program/scorer/score.ts
cat scores/scores.json
```
