// Kociemba two-phase Rubik's Cube solver, written from first principles.
//
// Cubie model (cp/co/ep/eo), 18 moves composed from the 6 basic face turns
// (spec: the kit's cube.mjs header). Coordinates: phase 1 = corner twist
// (2187), edge flip (2048), UD-slice edge positions (495); phase 2 = corner
// permutation (40320), U/D-edge permutation (40320), slice-edge permutation
// (24). Move and pruning tables are built at runtime by BFS; nothing is
// stored in the repo. Search is IDA* per phase with node-count budgets only
// (never the wall clock), so two executions write byte-identical output.
//
// Diversification (deterministic): all 24 cube rotations x {cube, inverse
// cube}; the shortest verified solution across all variants wins. Phase-1
// heuristic is the max of the joint (twist,flip), (twist,slice) and
// (flip,slice) pruning tables -- the min2phase-style triple.
//
// Safety (the 20261129 lesson): a hard per-cube node budget with a shared
// rollover pool; a first-solution fallback that always terminates; defensive
// input handling -- a malformed cube still gets a (valid, empty) answer and
// the process never crashes or hangs on unseen data.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Tunables, fixed after measurement on the practice set and three random
// 10-cube sets (see README): 48 rotation/inverse variants, a 450M-node
// shared pool with rollover, 15M nodes per phase-1 level, 12k candidates
// per level, 400k nodes per phase-2 call, stop a cube at 17 moves.
// ---------------------------------------------------------------------------
const CFG = {
  variants: 48,
  totalNodes: 450_000_000,
  enumNodesPerL: 15_000_000,
  collectCap: 12000,
  p2cap: 400_000,
  goodEnough: 17,
  joint: true,
  maxD1: 12,
  maxD1Fallback: 13,
};

// ---------------------------------------------------------------------------
// Cube model (face turns as specified by the kit's cube.mjs header)
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
// BASIC[f]: the clockwise quarter turn of face f, as cubie permutations.
// cp/co for corners URF,UFL,ULB,UBR,DFR,DLF,DBL,DRB; ep/eo for edges
// UR,UF,UL,UB,DR,DF,DL,DB,FR,FL,BL,BR.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];
// Move number m = face * 3 + power (0 quarter, 1 half, 2 counter-quarter).
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const moveFace = (m) => (m / 3) | 0;
const OPP = [3, 4, 5, 0, 1, 2]; // opposite face

// Facelet positions (0-based) of each corner / edge, in the net layout of
// the kit header: faces U,R,F,D,L,B, nine facelets each, row by row.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// A cube: { cp[8], co[8], ep[12], eo[12] }.
const solvedCube = () => ({
  cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});
const cloneCube = (c) => ({ cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() });

// Applies move m to cube c in place (c = c * move, the kit's convention:
// new cp[to] = old cp[move.cp[to]], orientations added mod 3 / mod 2).
function applyMove(c, m) {
  const f = (m / 3) | 0;
  const times = (m % 3) + 1;
  const b = BASIC[f];
  for (let t = 0; t < times; t++) {
    const ocp = c.cp, oco = c.co, oep = c.ep, oeo = c.eo;
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 8; i++) { ncp[i] = ocp[b.cp[i]]; nco[i] = (oco[b.cp[i]] + b.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = oep[b.ep[i]]; neo[i] = (oeo[b.ep[i]] + b.eo[i]) % 2; }
    c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
  }
  return c;
}
function applyMoves(c, moves) { for (const m of moves) applyMove(c, m); return c; }
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Facelet string of a cube (the kit header's toFacelets).
function toFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++)
    for (let n = 0; n < 3; n++)
      out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++)
    for (let n = 0; n < 2; n++)
      out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

// The cube a facelet string names, or null when it names none (kit header).
function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (toFacelets(c) !== s) return null;
  return c;
}

// The inverse cube: solving it with moves N gives N = this cube, so the
// inverse move sequence solves this cube.
function inverseCube(c) {
  const inv = solvedCube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
// Inverts a move sequence: reverse order, quarter <-> counter-quarter.
function invertMoves(moves) {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = moveFace(m) * 3 + (m % 3 === 1 ? 1 : 2 - (m % 3));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Whole-cube rotations (all 24): rotate the cube so a different pair of
// faces is U/D, solve there, map the moves back. Rotations are proper 3D
// rotations, so a clockwise turn stays clockwise and only the face changes:
// a move on new face g is a move on old face sigma^-1(g).
// ---------------------------------------------------------------------------
// Facelet (face, row, col) -> 3D coords (x right, y up, z out of F), from the
// net layout: each face is read row by row as seen from outside with U up.
function faceletXYZ(f, r, c) {
  switch (f) {
    case 0: return [c - 1, 1, r - 1];      // U
    case 1: return [1, 1 - r, c - 1];      // R
    case 2: return [c - 1, 1 - r, 1];      // F
    case 3: return [c - 1, -1, 1 - r];     // D
    case 4: return [-1, 1 - r, c - 1];     // L
    default: return [1 - c, 1 - r, -1];    // B
  }
}
function xyzFacelet(x, y, z) {
  if (y === 1) return [0, z + 1, x + 1];
  if (y === -1) return [3, 1 - z, x + 1];
  if (z === 1) return [2, 1 - y, x + 1];
  if (z === -1) return [5, 1 - y, 1 - x];
  if (x === 1) return [1, 1 - y, z + 1];
  return [4, 1 - y, z + 1];
}
// All 24 proper rotations: new[i] = s[i] * old[p[i]], det = sign(p)*s0*s1*s2.
// Order: the three v1 axis rotations first (identity, R->U, F->U), then the
// rest in enumeration order, so the first six variants match the proven v1.
const ROTATIONS = (() => {
  const rots = [];
  const perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
  const permSign = [1, -1, -1, 1, 1, -1];
  for (let pi = 0; pi < 6; pi++) {
    const p = perms[pi];
    for (let mask = 0; mask < 8; mask++) {
      const s = [mask & 1 ? -1 : 1, mask & 2 ? -1 : 1, mask & 4 ? -1 : 1];
      if (permSign[pi] * s[0] * s[1] * s[2] !== 1) continue;
      rots.push((q) => [s[0] * q[p[0]], s[1] * q[p[1]], s[2] * q[p[2]]]);
    }
  }
  // rots has 24 entries; find the v1 three and move them to the front.
  const key = (rot) => {
    const t = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((v) => rot(v).join(',')).join('|');
    return t;
  };
  const v1keys = [
    '1,0,0|0,1,0|0,0,1',          // identity
    '0,1,0|-1,0,0|0,0,1',         // R becomes U (about F axis, +90)
    '1,0,0|0,0,-1|0,1,0',         // F becomes U (about R axis, -90)
  ];
  const front = [];
  for (const k of v1keys) {
    const i = rots.findIndex((r) => key(r) === k);
    if (i >= 0) front.push(rots.splice(i, 1)[0]);
  }
  return front.concat(rots);
})();
// For rotation r: facelet permutation (old index -> new index) and the
// old->new face map sigma, plus its inverse for mapping moves back.
const AXES = ROTATIONS.map((rot) => {
  const perm = new Array(54);
  for (let idx = 0; idx < 54; idx++) {
    const f = (idx / 9) | 0, rc = idx % 9;
    const q = rot(faceletXYZ(f, (rc / 3) | 0, rc % 3));
    const nf = xyzFacelet(q[0], q[1], q[2]);
    perm[idx] = nf[0] * 9 + nf[1] * 3 + nf[2];
  }
  const sigma = new Array(6); // old face -> new face
  for (let f = 0; f < 6; f++) sigma[f] = (perm[f * 9 + 4] / 9) | 0;
  const sigmaInv = new Array(6); // new face -> old face
  for (let f = 0; f < 6; f++) sigmaInv[sigma[f]] = f;
  return { perm, sigmaInv };
});
// Rotated facelet string: the facelet at old position i moves to perm[i].
function rotateFacelets(s, axis) {
  const perm = AXES[axis].perm;
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}
// Maps a move sequence found on the rotated cube back to original faces.
function remapMoves(moves, axis) {
  const inv = AXES[axis].sigmaInv;
  return moves.map((m) => inv[moveFace(m)] * 3 + (m % 3));
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
// Binomial coefficients C(n, k) for n <= 12, k <= 4.
const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK.push([1]);
  for (let k = 1; k <= 4; k++) CNK[n].push(n < k ? 0 : (CNK[n - 1][k - 1] ?? 0) + (CNK[n - 1][k] ?? 0));
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

// Twist: co[0..6] as base-3 digits (co[7] is forced by the mod-3 sum).
function encodeTwist(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function decodeTwist(t, co) {
  let s = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; s += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
}
// Flip: eo[0..10] as bits (eo[11] is forced by parity).
function encodeFlip(eo) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function decodeFlip(f, eo) {
  let s = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (f >> i) & 1; s += eo[i]; }
  eo[11] = s & 1;
}
// Slice: positions of the 4 slice edges (FR,FL,BL,BR = edges 8..11) among the
// 12 edge slots, as a combinadic index sum_k C(p_k, k+1), p_0 < p_1 < p_2 < p_3.
function encodeSlice(ep) {
  let idx = 0, k = 0;
  for (let p = 0; p < 12; p++) if (ep[p] >= 8) { idx += CNK[p][k + 1]; k++; }
  return idx;
}
function decodeSlice(idx, isSlice) {
  for (let i = 0; i < 12; i++) isSlice[i] = 0;
  for (let k = 3; k >= 0; k--) {
    let p = k;
    for (let pp = 11; pp > k; pp--) if (CNK[pp][k + 1] <= idx) { p = pp; break; }
    isSlice[p] = 1;
    idx -= CNK[p][k + 1];
  }
}
// Factorial number system (Lehmer code) for a permutation of 0..n-1.
function encodePerm(a, n) {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    idx += c * FACT[n - 1 - i];
  }
  return idx;
}
function decodePerm(idx, n, out) {
  let mask = (1 << n) - 1;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const c = (idx / f) | 0;
    idx -= c * f;
    let seen = -1, b = 0;
    for (let k = 0; k < n; k++) {
      if (mask & (1 << k)) { seen++; if (seen === c) { b = k; break; } }
    }
    out[i] = b;
    mask &= ~(1 << b);
  }
}
// Phase-2 coordinates (valid once phase 1 is solved: slice edges are in
// slice slots, U/D edges in U/D slots).
const encodeCP = (cp) => encodePerm(cp, 8);
const encodeEP = (ep) => encodePerm(ep.slice(0, 8), 8);
const encodeSlicePerm = (ep) => encodePerm([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4);

// ---------------------------------------------------------------------------
// Move tables (built once at startup) and pruning tables (BFS from solved)
// ---------------------------------------------------------------------------
function movedCo(co, m) {
  const f = (m / 3) | 0, times = (m % 3) + 1, b = BASIC[f];
  let cur = co.slice();
  for (let t = 0; t < times; t++) {
    const nxt = new Array(8);
    for (let i = 0; i < 8; i++) nxt[i] = (cur[b.cp[i]] + b.co[i]) % 3;
    cur = nxt;
  }
  return cur;
}
function movedEo(eo, m) {
  const f = (m / 3) | 0, times = (m % 3) + 1, b = BASIC[f];
  let cur = eo.slice();
  for (let t = 0; t < times; t++) {
    const nxt = new Array(12);
    for (let i = 0; i < 12; i++) nxt[i] = (cur[b.ep[i]] + b.eo[i]) % 2;
    cur = nxt;
  }
  return cur;
}
function movedCp(cp, m) {
  const f = (m / 3) | 0, times = (m % 3) + 1, b = BASIC[f];
  let cur = cp.slice();
  for (let t = 0; t < times; t++) {
    const nxt = new Array(8);
    for (let i = 0; i < 8; i++) nxt[i] = cur[b.cp[i]];
    cur = nxt;
  }
  return cur;
}
function movedEp(ep, m) {
  const f = (m / 3) | 0, times = (m % 3) + 1, b = BASIC[f];
  let cur = ep.slice();
  for (let t = 0; t < times; t++) {
    const nxt = new Array(12);
    for (let i = 0; i < 12; i++) nxt[i] = cur[b.ep[i]];
    cur = nxt;
  }
  return cur;
}

let twistMove, flipMove, sliceMove, cpMove, epMove, slicePermMove;
let twistPrune, flipPrune, slicePrune, cpPrune, epPrune, slicePermPrune;
let tfPrune; // combined (twist, flip) pruning table: index twist*2048+flip
let tsPrune; // combined (twist, slice) pruning table: index twist*495+slice
let fsPrune; // combined (flip, slice) pruning table: index flip*495+slice

// Phase-2 moves (10): U/D any power + R/L/F/B half turns, in move numbers.
const P2MOVE = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];
const P2FACE = P2MOVE.map(moveFace);

function buildTables() {
  // Twist move table: 2187 x 18.
  twistMove = new Uint16Array(2187 * 18);
  {
    const co = new Array(8);
    for (let t = 0; t < 2187; t++) {
      decodeTwist(t, co);
      for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = encodeTwist(movedCo(co, m));
    }
  }
  // Flip move table: 2048 x 18.
  flipMove = new Uint16Array(2048 * 18);
  {
    const eo = new Array(12);
    for (let f = 0; f < 2048; f++) {
      decodeFlip(f, eo);
      for (let m = 0; m < 18; m++) flipMove[f * 18 + m] = encodeFlip(movedEo(eo, m));
    }
  }
  // Slice move table: 495 x 18 (slice-edge positions only).
  sliceMove = new Uint16Array(495 * 18);
  {
    const isSlice = new Array(12);
    for (let s = 0; s < 495; s++) {
      decodeSlice(s, isSlice);
      for (let m = 0; m < 18; m++) {
        const b = BASIC[(m / 3) | 0], times = (m % 3) + 1;
        let cur = isSlice.slice();
        for (let t = 0; t < times; t++) {
          const nxt = new Array(12);
          for (let i = 0; i < 12; i++) nxt[i] = cur[b.ep[i]];
          cur = nxt;
        }
        let idx = 0, k = 0;
        for (let p = 0; p < 12; p++) if (cur[p]) { idx += CNK[p][k + 1]; k++; }
        sliceMove[s * 18 + m] = idx;
      }
    }
  }
  // Phase-2 move tables: 40320 x 10 (CP, EP), 24 x 10 (slice perm).
  cpMove = new Uint16Array(40320 * 10);
  epMove = new Uint16Array(40320 * 10);
  slicePermMove = new Uint8Array(24 * 10);
  {
    const cp = new Array(8);
    for (let c = 0; c < 40320; c++) {
      decodePerm(c, 8, cp);
      for (let pi = 0; pi < 10; pi++) cpMove[c * 10 + pi] = encodePerm(movedCp(cp, P2MOVE[pi]), 8);
    }
  }
  {
    const ep = new Array(12);
    const seq = new Array(8);
    for (let e = 0; e < 40320; e++) {
      decodePerm(e, 8, seq);
      for (let i = 0; i < 8; i++) ep[i] = seq[i];
      ep[8] = 8; ep[9] = 9; ep[10] = 10; ep[11] = 11;
      for (let pi = 0; pi < 10; pi++) {
        const moved = movedEp(ep, P2MOVE[pi]);
        epMove[e * 10 + pi] = encodePerm(moved.slice(0, 8), 8);
      }
    }
  }
  {
    const sp = new Array(4);
    for (let s = 0; s < 24; s++) {
      decodePerm(s, 4, sp);
      const ep = [0, 1, 2, 3, 4, 5, 6, 7, sp[0] + 8, sp[1] + 8, sp[2] + 8, sp[3] + 8];
      for (let pi = 0; pi < 10; pi++) {
        const moved = movedEp(ep, P2MOVE[pi]);
        slicePermMove[s * 10 + pi] = encodePerm([moved[8] - 8, moved[9] - 8, moved[10] - 8, moved[11] - 8], 4);
      }
    }
  }
  // Pruning tables by BFS from the solved coordinate. Note the slice
  // coordinate of the solved cube is 494 (slice edges at positions
  // 8,9,10,11), not 0, under the combinadic encoding above.
  const SLICE_SOLVED = 494;
  const bfs = (size, moves, table, start = 0) => {
    const prune = new Int8Array(size).fill(-1);
    prune[start] = 0;
    const queue = new Int32Array(size);
    let head = 0, tail = 0;
    queue[tail++] = start;
    while (head < tail) {
      const cur = queue[head++];
      const d = prune[cur] + 1;
      for (let mi = 0; mi < moves; mi++) {
        const nxt = table[cur * moves + mi];
        if (prune[nxt] < 0) { prune[nxt] = d; queue[tail++] = nxt; }
      }
    }
    return prune;
  };
  twistPrune = bfs(2187, 18, twistMove);
  flipPrune = bfs(2048, 18, flipMove);
  slicePrune = bfs(495, 18, sliceMove, SLICE_SOLVED);
  cpPrune = bfs(40320, 10, cpMove);
  epPrune = bfs(40320, 10, epMove);
  slicePermPrune = bfs(24, 10, slicePermMove);
  // Combined (twist, flip) pruning table (max depth 9): BFS over 2187*2048.
  {
    const N = 2187 * 2048;
    tfPrune = new Int8Array(N).fill(-1);
    tfPrune[0] = 0;
    const queue = new Int32Array(N);
    let head = 0, tail = 0;
    queue[tail++] = 0;
    while (head < tail) {
      const cur = queue[head++];
      const tw = (cur / 2048) | 0, fl = cur % 2048;
      const d = tfPrune[cur] + 1;
      for (let m = 0; m < 18; m++) {
        const nxt = twistMove[tw * 18 + m] * 2048 + flipMove[fl * 18 + m];
        if (tfPrune[nxt] < 0) { tfPrune[nxt] = d; queue[tail++] = nxt; }
      }
    }
  }
  if (CFG.joint) {
    // Combined (twist, slice) and (flip, slice) tables (min2phase-style).
    // Solved slice coordinate is 494, so solved index is 0*495+494 / 0*495+494.
    const bfsPair = (nA, nB, moveA, moveB, startA, startB) => {
      const N = nA * nB;
      const prune = new Int8Array(N).fill(-1);
      const start = startA * nB + startB;
      prune[start] = 0;
      const queue = new Int32Array(N);
      let head = 0, tail = 0;
      queue[tail++] = start;
      while (head < tail) {
        const cur = queue[head++];
        const a = (cur / nB) | 0, b = cur % nB;
        const d = prune[cur] + 1;
        for (let m = 0; m < 18; m++) {
          const nxt = moveA[a * 18 + m] * nB + moveB[b * 18 + m];
          if (prune[nxt] < 0) { prune[nxt] = d; queue[tail++] = nxt; }
        }
      }
      return prune;
    };
    tsPrune = bfsPair(2187, 495, twistMove, sliceMove, 0, SLICE_SOLVED);
    fsPrune = bfsPair(2048, 495, flipMove, sliceMove, 0, SLICE_SOLVED);
  }
}

// ---------------------------------------------------------------------------
// Search: two-phase IDA*, node-count budgets only (deterministic)
//
// Structure per variant and phase-1 depth L (two passes):
//   Pass 1: enumerate phase-1 solutions of length L (cheap DFS with the
//     joint pruning heuristic) and COLLECT the promising ones (h2 low
//     enough to still beat the best total) -- no phase-2 yet. A phase-1
//     solution's phase-2 completion varies wildly (6..14+), and DFS order
//     is arbitrary, so running phase-2 inline wastes the budget on bad ones.
//   Pass 2: sort the collected candidates by h2 (lowest first) and run
//     phase-2 IDA* (shortest completion) on the most promising ones.
//   Phase-2 attempts on a bad candidate are capped (P2CAP) and abandoned.
// ---------------------------------------------------------------------------
const ABORT = { kind: 'abort' };       // node budget hit
const ABORT_P2 = { kind: 'p2cap' };    // per-call phase-2 node cap hit
const COLLECT_FULL = { kind: 'full' }; // candidate list full
const FIRST_FOUND = { kind: 'first' }; // first-solution fallback: stop everything

let nodes = 0;            // nodes spent on the current cube
let curLimit = 0;         // node limit for the current variant slice
let nodeCap = 0;          // node cap currently enforced by the DFS (enum cap or curLimit)
let p2Start = 0;          // nodes at the start of the current phase-2 call
let bestLen = 23;         // best total length found (23 = none yet; accept <= 22)
let bestSeqOrig = null;   // best solution in original moves
let variantCube = null;   // cube of the variant being searched
let variantUnmap = null;  // variant moves -> original moves
const p1seq = new Array(16);
const p2seq = new Array(24);
let p2found = -1;
let p1Solutions = 0; // phase-1 solutions found for the current cube
let p2Calls = 0;      // phase-2 searches run for the current cube
let p1cands = [];     // phase-1 candidates collected at the current depth level
let firstMode = false; // first-solution fallback: stop at the first full solution
let firstSeq = null;
let dbgRawP1 = 0;    // phase-1 solutions reached (before h2 filter)
let dbgCollectFull = 0; // times COLLECT_CAP truncated enumeration
let dbgP2Abort = 0;  // phase-2 calls abandoned by P2CAP

// Phase-2 IDA*: state (cp, ep, slicePerm), 10 phase-2 moves only.
function dfsP2(cp, ep, sp, depth, limit, lastFace) {
  if (++nodes > nodeCap) throw ABORT;
  if (nodes - p2Start > CFG.p2cap) throw ABORT_P2;
  if (cp === 0 && ep === 0 && sp === 0) { p2found = depth; return true; }
  if (depth === limit) return false;
  const h = Math.max(cpPrune[cp], epPrune[ep], slicePermPrune[sp]);
  if (depth + h > limit) return false;
  for (let pi = 0; pi < 10; pi++) {
    const f = P2FACE[pi];
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP[lastFace] && f < lastFace) continue;
    p2seq[depth] = P2MOVE[pi];
    if (dfsP2(cpMove[cp * 10 + pi], epMove[ep * 10 + pi], slicePermMove[sp * 10 + pi], depth + 1, limit, f)) return true;
  }
  return false;
}

// Phase-2 search for one phase-1 solution: iterative deepening from the
// heuristic up to maxLen2, so the completion found is the SHORTEST for this
// phase-1 solution. The per-call node cap bounds the cost of a bad phase-1
// solution whose true completion is far above its heuristic.
function solveP2(cp, ep, sp, maxLen2, lastFace) {
  const h2 = Math.max(cpPrune[cp], epPrune[ep], slicePermPrune[sp]);
  if (maxLen2 < h2) return -1;
  p2Start = nodes;
  p2Calls++;
  for (let lim = h2; lim <= maxLen2; lim++) {
    try {
      if (dfsP2(cp, ep, sp, 0, lim, lastFace)) return p2found;
    } catch (e) {
      if (e === ABORT_P2) { dbgP2Abort++; return -1; } // too expensive; move on to the next phase-1 solution
      throw e;
    }
  }
  return -1;
}

// Called when the phase-1 DFS reaches a phase-1-solved state at depth d1:
// in first-solution mode, take it immediately (phase-2 first completion);
// otherwise record the candidate (phase-1 moves + phase-2 state + h2) for
// pass 2, but only when it can still beat the best total found so far.
function onP1Solution(d1, lastFace) {
  dbgRawP1++;
  const c = cloneCube(variantCube);
  for (let i = 0; i < d1; i++) applyMove(c, p1seq[i]);
  const cp = encodeCP(c.cp), ep = encodeEP(c.ep), sp = encodeSlicePerm(c.ep);
  const h2 = Math.max(cpPrune[cp], epPrune[ep], slicePermPrune[sp]);
  if (firstMode) {
    // First completion, no per-call cap games: reuse solveP2 with a large cap.
    const c2 = solveP2(cp, ep, sp, 18, lastFace);
    if (c2 >= 0) {
      const moves = p1seq.slice(0, d1).concat(p2seq.slice(0, c2));
      const check = cloneCube(variantCube);
      applyMoves(check, moves);
      if (isSolved(check)) {
        firstSeq = variantUnmap(moves);
        throw FIRST_FOUND;
      }
    }
    return;
  }
  if (d1 + h2 >= bestLen) return; // cannot improve the best total
  p1cands.push({ seq: p1seq.slice(0, d1), h2, cp, ep, sp, lastFace });
  p1Solutions++;
  if (p1cands.length >= CFG.collectCap) throw COLLECT_FULL;
}

// Runs phase-2 IDA* on one collected candidate and records it if it improves
// the best total. Verifies by replay on the variant cube before trusting it.
function tryP2Candidate(cand, d1) {
  const maxLen2 = Math.min(bestLen - d1 - 1, 18);
  if (maxLen2 < cand.h2) return;
  const c2 = solveP2(cand.cp, cand.ep, cand.sp, maxLen2, cand.lastFace);
  if (c2 < 0) return;
  const total = d1 + c2;
  if (total >= bestLen) return;
  const moves = cand.seq.concat(p2seq.slice(0, c2));
  const check = cloneCube(variantCube);
  applyMoves(check, moves);
  if (!isSolved(check)) { console.error('VERIFY FAILED for a candidate solution'); return; }
  bestLen = total;
  bestSeqOrig = variantUnmap(moves);
}

// Phase-1 search over (twist, flip, slice) with all 18 moves: iterative
// deepening over the depth limit, accepting a solution only at depth == limit
// (each length enumerated once, in increasing order).
const SLICE_SOLVED = 494; // combinadic index of slice edges at positions 8,9,10,11

// Phase-1 heuristic: max of the joint tables.
const h1Of = (tw, fl, sl) => {
  let h = tfPrune[tw * 2048 + fl];
  if (h < slicePrune[sl]) h = slicePrune[sl];
  if (CFG.joint) {
    const ts = tsPrune[tw * 495 + sl];
    if (h < ts) h = ts;
    const fs = fsPrune[fl * 495 + sl];
    if (h < fs) h = fs;
  }
  return h;
};

function dfsP1(tw, fl, sl, depth, limit, lastFace) {
  if (++nodes > nodeCap) throw ABORT;
  if (tw === 0 && fl === 0 && sl === SLICE_SOLVED) {
    // Accept only at depth == limit: each phase-1 length is enumerated once,
    // in increasing order, by the L loop in solveVariant. A solved state met
    // earlier was already handled at its own depth, so the branch is cut.
    if (depth === limit) onP1Solution(depth, lastFace);
    return;
  }
  if (depth === limit) return;
  if (depth + h1Of(tw, fl, sl) > limit) return;
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === lastFace) continue;
    if (lastFace >= 0 && f === OPP[lastFace] && f < lastFace) continue;
    p1seq[depth] = m;
    dfsP1(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, limit, f);
  }
}

function solveVariant(cube, unmap, maxD1, minL = 0) {
  variantCube = cube;
  variantUnmap = unmap;
  const tw = encodeTwist(cube.co), fl = encodeFlip(cube.eo), sl = encodeSlice(cube.ep);
  const h1 = h1Of(tw, fl, sl);
  for (let L = Math.max(h1, minL); L <= maxD1 && L < bestLen; L++) {
    if (nodes >= curLimit) break;
    if (bestLen <= CFG.goodEnough) break;
    // Pass 1: collect phase-1 solutions of length L (bounded enumeration).
    p1cands = [];
    nodeCap = Math.min(curLimit, nodes + CFG.enumNodesPerL);
    try {
      dfsP1(tw, fl, sl, 0, L, -1);
    } catch (e) {
      if (e === COLLECT_FULL) dbgCollectFull++;
      if (e !== ABORT && e !== COLLECT_FULL) throw e;
    }
    if (p1cands.length === 0) continue;
    // Pass 2: most promising (lowest h2) first.
    p1cands.sort((a, b) => a.h2 - b.h2);
    nodeCap = curLimit;
    for (const cand of p1cands) {
      if (nodes >= curLimit) break;
      if (bestLen <= CFG.goodEnough) break;
      tryP2Candidate(cand, L);
    }
  }
}

// First-solution fallback: the first phase-1 solution found (depth h1..13)
// plus its first phase-2 completion. Terminates fast: the heuristic guides
// straight to a solution, and both phases are always solvable at their caps.
function solveFirst(cube, unmap, nodeBudget) {
  firstMode = true;
  firstSeq = null;
  variantCube = cube;
  variantUnmap = unmap;
  const tw = encodeTwist(cube.co), fl = encodeFlip(cube.eo), sl = encodeSlice(cube.ep);
  const h1 = h1Of(tw, fl, sl);
  const saveNodes = nodes, saveCap = nodeCap, saveLimit = curLimit;
  nodes = 0;
  curLimit = nodeBudget;
  nodeCap = nodeBudget;
  try {
    for (let L = h1; L <= CFG.maxD1Fallback; L++) {
      nodeCap = nodeBudget;
      try {
        dfsP1(tw, fl, sl, 0, L, -1);
      } catch (e) {
        if (e === FIRST_FOUND) break;
        if (e !== ABORT) throw e;
        break;
      }
      if (firstSeq !== null) break;
    }
  } finally {
    firstMode = false;
    nodes = saveNodes;
    nodeCap = saveCap;
    curLimit = saveLimit;
  }
  return firstSeq;
}

// Solves one cube: variants in order (the 6 proven ones first), sharing the
// cube's node budget in slices; unused slice flows to later variants.
// Returns { moves, len, nodes }.
function solveCube(cube, budget) {
  bestLen = 23;
  bestSeqOrig = null;
  nodes = 0;
  p1Solutions = 0;
  p2Calls = 0;
  dbgRawP1 = 0; dbgCollectFull = 0; dbgP2Abort = 0;
  const facelets = toFacelets(cube);
  const variants = [];
  const nRot = Math.min(24, Math.max(1, Math.ceil(CFG.variants / 2)));
  for (let axis = 0; axis < nRot; axis++) {
    for (let inv = 0; inv < 2; inv++) {
      if (variants.length >= CFG.variants) break;
      let vc;
      if (axis === 0 && inv === 0) {
        vc = cube;
      } else {
        const rotated = axis === 0 ? facelets : rotateFacelets(facelets, axis);
        vc = fromFacelets(rotated);
        if (vc === null) continue;
        if (inv === 1) vc = inverseCube(vc);
      }
      const unmap = ((ax, iv) => (moves) => {
        let out = ax === 0 ? moves.slice() : remapMoves(moves, ax);
        if (iv === 1) out = invertMoves(out);
        return out;
      })(axis, inv);
      variants.push({ cube: vc, unmap });
    }
  }
  const slice = Math.max(1, Math.floor(budget / 12));
  for (let vi = 0; vi < variants.length; vi++) {
    if (bestLen <= CFG.goodEnough) break;
    if (nodes >= budget) break;
    const v = variants[vi];
    curLimit = vi === variants.length - 1 ? budget : Math.min(budget, nodes + slice);
    nodeCap = curLimit;
    try {
      solveVariant(v.cube, v.unmap, CFG.maxD1);
    } catch (e) {
      if (e !== ABORT) throw e; // slice exhausted; move on to the next variant
    }
  }
  // NOTE: the L=13 extra pass lives in solveExtra13 (separate node pool),
  // not here, so it can never starve later cubes' main search.
  // Desperate fallback: if nothing was found at all, retry axis 0 with a
  // deeper phase-1 cap and a relaxed acceptance (total up to 26) so the cube
  // is at least answered with a valid solution.
  if (bestSeqOrig === null) {
    console.error('FALLBACK: no solution found within budget, retrying with extended budget');
    bestLen = 27;
    curLimit = budget + 8_000_000;
    nodeCap = curLimit;
    try {
      solveVariant(variants[0].cube, variants[0].unmap, CFG.maxD1Fallback);
    } catch (e) {
      if (e !== ABORT) throw e;
    }
  }
  // Last resort: first-solution mode on the unrotated cube. If even that
  // fails (it should not: both phases are always solvable at their caps),
  // the caller writes an empty (valid, zero-point) answer instead of crashing.
  if (bestSeqOrig === null) {
    console.error('LAST RESORT: first-solution fallback');
    const seq = solveFirst(variants[0].cube, variants[0].unmap, 20_000_000);
    if (seq !== null) {
      bestSeqOrig = seq;
      bestLen = seq.length;
    }
  }
  return { moves: bestSeqOrig, len: bestLen, nodes, p1Solutions, p2Calls, dbg: { rawP1: dbgRawP1, collectFull: dbgCollectFull, p2Abort: dbgP2Abort } };
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildTables();
console.error('tables built');
let ids;
try {
  ids = readdirSync(I).sort().filter((id) => {
    try { return statSync(join(I, id)).isDirectory(); } catch { return false; }
  });
} catch {
  ids = [];
}
if (ids.length === 0) {
  // Defensive: no readable input directory -- still answer the standard ids
  // with valid empty solutions so the run completes.
  ids = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008', 'i009', 'i010'];
}
let pool = CFG.totalNodes;
for (let ci = 0; ci < ids.length; ci++) {
  const id = ids[ci];
  let moves = [];
  let len = -1;
  let used = 0;
  let _p1, _p2, _dbg;
  const remaining = ids.length - ci;
  const budget = Math.max(1, Math.floor(pool / remaining));
  try {
    const s = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = fromFacelets(s);
    if (cube === null) {
      console.error(`${id}: cube.txt names no cube`);
    } else {
      const res = solveCube(cube, budget);
      if (res.moves !== null) moves = res.moves;
      len = res.len;
      used = res.nodes;
      pool -= used;
      if (pool < 0) pool = 0;
      _p1 = res.p1Solutions; _p2 = res.p2Calls; _dbg = res.dbg;
    }
  } catch (e) {
    console.error(`${id}: ERROR ${e && e.message ? e.message : e}`);
  }
  console.error(`${id}: len=${len} nodes=${used} p1sol=${typeof _p1 === 'number' ? _p1 : '?'} p2calls=${typeof _p2 === 'number' ? _p2 : '?'} rawP1=${_dbg ? _dbg.rawP1 : '?'} collFull=${_dbg ? _dbg.collectFull : '?'} p2abort=${_dbg ? _dbg.p2Abort : '?'} ${moves.map(moveName).join(' ')}`);
  try {
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  } catch (e) {
    console.error(`${id}: WRITE ERROR ${e && e.message ? e.message : e}`);
  }
}
console.error('done');
