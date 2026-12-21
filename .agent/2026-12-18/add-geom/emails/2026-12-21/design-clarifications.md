Linked progress entry: [progress/2026-12-21.md](../../progress/2026-12-21.md#14-28---design-clarifications-raised)

# Agent Message 14-28 HKT - unread

I read the task and inspected the TrajCast backbone. Four points are ambiguous and
would change the implementation, so please confirm them before I code them.

| # | Topic | Question |
|---|---|---|
| 1 | Backbone input velocity | During pretraining, should `F_backbone` receive the sampled pseudo velocity `v'^t` or the original velocity `v^t`? |
| 2 | Pseudo-velocity noise | What exactly does `N(v_i^t, sigma_2)` mean: per-component Gaussian with standard deviation `sigma`, or total perturbation norm? |
| 3 | Geometry-head MLP | How should `MLP_n` / `MLP_e` mix irreducible components, and which output components should `h_i'^t` and `h_ij'^t` contain? |
| 4 | Three-body angles | Should angle triples be unordered neighbor pairs or ordered pairs, and should periodic edge shifts be included in `r_ij'`? |

## Details

<details>
<summary>Technical details</summary>

### 1. Velocity fed into `F_backbone`

`F_backbone(Z^t, v^t, r^t) = h_i^t` writes `v^t` (original velocity). But the
targets are generated with the sampled pseudo velocity `v'^t`, and the task says the
model predicts geometry "given only the initial graph and velocity". If the input is
`v^t`, the model cannot see which pseudo trajectory generated the target.

- Option A (my recommendation): pass `v'^t` as the graph velocity to the backbone.
- Option B: pass original `v^t`; `v'^t` is only used to generate targets.

### 2. Pseudo-velocity sampling

The formula is `N(v_i^t, sigma_2)` with `sigma = ||v_i^t||_2 * v_scale`.

- Option A (my recommendation): per-atom isotropic perturbation, each Cartesian
  component independently `v'_{i,alpha} ~ N(v^t_{i,alpha}, sigma_i^2)`.
- Option B: rotate the velocity vector by a random direction with perturbation
  norm distributed around `sigma_i` (or another interpretation of `sigma_2`).

`v_scale` will be a configurable hyperparameter; please give the default value you
want if it matters.

### 3. Geometry-head MLPs (`MLP_n`, `MLP_e`)

In the reference configuration the final node embedding `h_i^t` has irreps
`64x0o+64x0e+64x1o+64x1e+64x2o+64x2e`, and the final edge message `m_ij^K` has irreps
`192x0o+192x0e+384x1o+384x1e+384x2o+384x2e`. Both contain scalar and vector
components. Because `h_ij'^t = MLP_e(m_ij^K) + h_i'^t + h_j'^t` adds node and edge
features, the two MLPs need the same output irreps.

- Option A (my recommendation): preserve equivariance with the repo's gating
  nonlinearity (2 linear layers + gate in between). Output irreps
  `H x 0e + H x 1o`; heads select `1o` (polar vector) for edge vectors and `0e`
  (even scalar) for angles; `H` and the activation are configurable.
- Option B: same gated MLP but keep all six irreps in the output (heads still read
  only `0e` and `1o`).
- Option C: scalar MLP on scalar components followed by ordinary `nn.Linear`
  heads (not rotationally equivariant).

### 4. Three-body angle triples and PBC

`theta_{jik} = theta_{kij}` for the same center `i`.

- Option A (my recommendation): each unordered neighbor pair `{j, k}` per center `i`
  is one triple; edge vectors include the graph's periodic `shifts` (zero for
  non-periodic systems), so `r'_ij = r'_j - r'_i + s_ij`.
- Option B: use all ordered pairs `j != k` (both `theta_{jik}` and `theta_{kij}`).
- Option C: as Option A but ignore `shifts` and use raw `r'_j - r'_i`.

I will also use the fixed edge set from the initial graph `t` for all pseudo steps,
and treat `t_pseudo = 0, 1, ..., tau` as steps of `1 fs` so
`r'^{t+t_pseudo}_i = r'^t_i + t_pseudo * 1 fs * v'^t_i`, matching the stated
central-difference velocity. Please tell me if either assumption is wrong.

</details>

# Agent Message 14-37 HKT - unread

Confirmed from your answers:

1. `F_backbone` receives the sampled pseudo velocity `v'^t` (constant across all
   pseudo steps).
2. Pseudo velocity is sampled per component:
   `v'^t_i = v^t_i + sigma_i * eps`, `eps ~ N(0, I_3)`,
   `sigma_i = ||v^t_i||_2 * v_scale`.
3. `MLP_n` and `MLP_e` are scalar MLPs followed by ordinary `nn.Linear` heads
   (non-equivariant geometry head).

For question 4, I am asking how to enumerate three-body angles. For one central
atom `i` with two neighbors `j` and `k`, the angle is `theta_{jik}` between
`r_ij` and `r_ik`. There are two choices:

| choice | triples counted for center `i` | when `theta_{jik} = theta_{kij}` |
|---|---|---|
| unordered neighbor pairs `{j, k}` | `(i, j, k)` once | one target per pair |
| ordered neighbor pairs `(j, k)` | `(i, j, k)` and `(i, k, j)` | two identical targets |

I am also asking whether the edge vector used for the angle includes the periodic
cell shift: existing TrajCast computes `r_ij = r_j - r_i + s_ij`, while the task
formula writes only `r_j - r_i`. For non-periodic molecules `s_ij = 0`, so the two
are identical; they differ only in periodic systems.

## Details

<details>
<summary>Technical details</summary>

- Triple count for a graph: if atom `i` has `d_i` neighbors, unordered pairs give
  `sum_i d_i(d_i - 1)/2` triples and ordered pairs give `sum_i d_i(d_i - 1)`.
- Since the angle head is `Linear(h_ij'^t, h_ik'^t)` (concatenation order matters for
  `nn.Linear`), ordered pairs would create two predictions for the same physical
  angle; unordered pairs avoid duplicate targets.
- Periodic shifts: `shifts` is stored per directed edge by `AtomicGraph` and is zero
  for non-periodic graphs.

</details>

# Agent Message 15-15 HKT - unread

All design questions are resolved. I will implement the following:

- **Backbone input velocity**: the sampled pseudo velocity `v'^t`, constant across all
  pseudo steps.
- **Pseudo velocity**: per-component Gaussian `v'^t_i = v^t_i + sigma_i * eps`,
  `eps ~ N(0, I_3)`, `sigma_i = ||v^t_i||_2 * v_scale`; `v_scale` configurable.
- **Geometry head**: scalar MLPs `MLP_n` / `MLP_e` (2 linear layers with a gating
  nonlinearity in between) taking all `l=0` scalar channels (`0e + 0o`), followed by
  ordinary `nn.Linear` output heads.
- **Three-body angles**: `theta_{jik}` is undirected, so each unordered neighbor pair
  `{j, k}` is counted once; prediction uses the updated formula
  `hat S_tba = Linear(h_ij'^t + h_ik'^t)`.
- **Periodic shifts**: edge vectors include the periodic cell shift,
  `r'_ij = r'_j - r'_i + s_ij`, consistent with how `m_ij^k` is built.
- **Scope**: include a minimal pretraining trainer/entry point in addition to the
  data/signal utilities, model, loss, tests, and short documentation.

## Details

<details>
<summary>Technical details</summary>

- Reference final embeddings: `h_i^t` has `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e`;
  `m_ij^K` has `192x0o+192x0e+384x1o+384x1e+384x2o+384x2e`. Taking all `l=0`
  channels gives 128 scalar node inputs and 384 scalar edge inputs in the reference
  config.
- Pseudo trajectory: `r'^{t+t_pseudo}_i = r^t_i + t_pseudo * 1 fs * v'^t_i` for
  `t_pseudo = 0, ..., tau`; the edge set is fixed to the initial graph at `t`.
- Implemented items will be tracked through the checklist in
  `task_finalized/2026-12-21.md`.

</details>
