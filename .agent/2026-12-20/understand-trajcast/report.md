# TrajCast model architecture

This report explains how TrajCast predicts the next state of an atomistic system. It
focuses on the paper-style model implemented by `EfficientTrajCastModel` and follows the
architecture described in the TrajCast paper, using the code in this repository as the
source of truth for every formula and shape.

## One step from atoms to atoms

TrajCast does not predict forces for numerical integration. Given the positions,
chemical element types, and velocities of all atoms, it predicts one displacement vector
and one new velocity vector per atom for a chosen time step. Repeating this prediction
step by step produces a trajectory. The predictions are refined before they are returned
so that total linear momentum (and, optionally for isolated molecules, total angular
momentum) is conserved. The paper additionally rescales velocities with a thermostat
during long rollouts.

## Encoding atoms, bonds, and velocities

Each atom is described by a one-hot vector of its chemical element, and each nearby pair
of atoms (a directed edge) is described by the length and direction of their separation.
Edge lengths are expanded in a learnable radial basis with a smooth cutoff; edge and
velocity directions are expanded in spherical harmonics; each velocity magnitude is
expanded in a Gaussian basis weighted by the atom's chemical element. These quantities
form the initial per-atom features, which are projected into a set of geometric feature
channels up to a maximum rotation order.

## Passing messages between atoms

A stack of message-passing layers updates the per-atom features. In each layer, messages
from neighboring atoms are built by a Clebsch-Gordan tensor product of node features with
edge spherical harmonics, with weights produced by a small neural network from the edge
length encoding. Messages are summed over neighbors and contracted. They are then
combined by a second tensor product with velocity spherical harmonics, weighted by a
neural network of the element-aware velocity encoding. A gated non-linearity is applied,
a species-dependent linear residual from the previous node features is added, and the
result is rescaled.

## Producing the step and conserving momentum

After the last message-passing layer, the vector part of the per-atom features is passed
through two linear layers to produce three displacement components and three velocity
components per atom. A conservation layer removes excess total linear momentum and
center-of-mass displacement, and optionally removes excess angular momentum using the
inertia tensor. The returned predictions are in normalized units; the RMS target scales
are stored on the model and used to restore physical units.

## Training and rolling out a trajectory

Training compares the predicted displacements and new velocities with targets computed
from consecutive trajectory frames, using a weighted mean-squared error on the
RMS-normalized observations. For rollout, the predicted normalized displacement and
velocity are multiplied by their respective RMS scales, the displacement is added to the
positions, and an optional CSVR thermostat rescales the velocities. Neighbor lists are
rebuilt and the step repeats.

## Model variants in the code

`EfficientTrajCastModel` is the architecture used in the training and forecasting
notebooks. `TrajCastModel` is an older variant with species-only scalar initial features
and a different first message-passing layer, while `FlexibleModel` assembles an arbitrary
layer sequence from a configuration dictionary. The report's equations describe
`EfficientTrajCastModel` unless a subsection says otherwise.

## Details

<details>
<summary>Details</summary>

### Notation and shapes

Tensors are written with their shape as `[rows, columns]`. For a single graph, `N` is
the number of atoms (nodes) and `M` is the number of directed edges. For a batched graph
of `B` configurations, nodes and edges are concatenated so that `N = sum_b N_b` and
`M = sum_b M_b`; per-graph quantities are indexed through the batch vector. Irreps follow
e3nn notation `m x l p`, where `m` is multiplicity, `l` is rotation order, and parity
`p` is `e` (even, `+1`) or `o` (odd, `-1`); its dimension is `m(2l+1)`. In particular,
`0e` is a scalar and `1o` is a three-dimensional vector.

| Symbol | Meaning | Config/code name | Reference value |
|---|---|---|---|
| `N` | atoms (nodes) in graph or batch | `num_nodes` | 5 in shape probe |
| `M` | directed edges in graph or batch | `num_edges` | 20 in shape probe |
| `B` | graphs in a batch | `num_graphs` | 1 in shape probe |
| `Z` | number of chemical element types | `num_chem_elements` | 4 |
| `C` | hidden channels per irrep | `num_hidden_channels` | 64 |
| `L` | maximum rotation order | `max_rotation_order` | 2 |
| `K` | number of message-passing layers | `num_mp_layers` | 5 |
| `R_e` | edge radial basis functions | `num_edge_rbf` | 8 |
| `R_v` | velocity radial basis functions | `num_vel_rbf` | 8 |
| `r_cut` | edge cutoff radius | `edge_cutoff` | 5.0 |
| `p` | polynomial cutoff power | `num_edge_poly_cutoff` | 6 |
| `v_max` | upper bound of velocity basis | `vel_max` | 0.2 |
| `N_bar` | average number of neighbors | `avg_num_neighbors` | 10.0 |
| `s_d` | RMS scale of displacement targets | `rms_targets[0]` | 0.5 in shape probe |
| `s_v` | RMS scale of velocity targets | `rms_targets[1]` | 0.01 in shape probe |
| `mu_d, mu_v` | target means | `mean_targets` | 0.0, 0.0 |

The reference configuration used for the numeric shapes in this report is
`num_chem_elements=4`, `num_hidden_channels=64`, `max_rotation_order=2`,
`num_mp_layers=5`, `num_edge_rbf=8`, `num_vel_rbf=8`, `edge_cutoff=5.0`,
`num_edge_poly_cutoff=6`, `vel_max=0.2`, `avg_num_neighbors=10.0`, with
`o3_backend="e3nn"`.

### Input graph and target normalization

The model receives one `AtomicGraph` per configuration. The forward pass first computes
edge vectors and lengths from positions, edge indices, and periodic shifts. For a
directed edge from receiver `i = edge_index[0]` to sender `j = edge_index[1]`, with
periodic cell shift `s_ij`, the edge vector, length, and unit direction are

$$
\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i + \mathbf{s}_{ij}, \qquad
r_{ij} = \lVert \mathbf{r}_{ij} \rVert_2, \qquad
\hat{\mathbf{r}}_{ij} = \frac{\mathbf{r}_{ij}}{r_{ij}} .
$$

Input: `pos` `[N,3]`, `edge_index` `[2,M]`, `shifts` `[M,3]`; output: `edge_vectors`
`[M,3]`, `edge_lengths` `[M,1]`, unit direction `[M,3]`.
Code: [`trajcast/data/atomic_graph.py:149-155`](../../../trajcast/data/atomic_graph.py#L149-L155),
[`trajcast/nn/_message_passing.py:398-411`](../../../trajcast/nn/_message_passing.py#L398-L411).

Edges are the ordered pairs inside the cutoff radius,

$$
\mathcal{E} = \{(i,j) : r_{ij} < r_{\mathrm{cut}}\},
$$

Input: positions `[N,3]`, cutoff `r_cut`, cell/PBC; output: `edge_index` `[2,M]` and
`shifts` `[M,3]`. The non-periodic path uses `torch_cluster.radius_graph` and the
periodic path uses `ase.neighborlist.primitive_neighbor_list`.
Code: [`trajcast/data/atomic_graph.py:70-82`](../../../trajcast/data/atomic_graph.py#L70-L82),
[`trajcast/utils/atomic_computes.py:304-351`](../../../trajcast/utils/atomic_computes.py#L304-L351).

The model predicts normalized targets. `NormalizationLayer` is the first layer of
`EfficientTrajCastModel`'s encoding sequence; when the graph carries the target fields
`displacements` (`y^{(d)}_i = Delta r_i`) and `update_velocities` (`y^{(v)}_i = v'_i`),
it overwrites them in place with

$$
\widehat{\mathbf{y}}^{(f)}_i = \frac{\mathbf{y}^{(f)}_i - \mu_f}{s_f},
\qquad
s_f = \sqrt{\frac{1}{3|\mathcal{D}|}\sum_{a\in\mathcal{D}}\lVert \mathbf{y}^{(f)}_a \rVert_2^2},
\qquad \mu_f = 0,
\qquad f\in\{d,v\}.
$$

Input: target fields `displacements` `[N,3]` and `update_velocities` `[N,3]` (and
precomputed scales `rms_targets`); output: normalized target fields `[N,3]` each. The
layer skips fields absent from the graph (inference). RMS scales are computed from the
training dataset in `Trainer` and passed as `rms_targets`, while `mean_targets` are set to
zero. The stored scales are used by `Forecast` to restore physical units.
Code: [`trajcast/nn/_normalization.py:53-66`](../../../trajcast/nn/_normalization.py#L53-L66),
[`trajcast/model/models.py:226-232`](../../../trajcast/model/models.py#L226-L232),
[`trajcast/model/training.py:157-166`](../../../trajcast/model/training.py#L157-L166),
[`trajcast/model/forecast.py:282-286`](../../../trajcast/model/forecast.py#L282-L286),
[`trajcast/data/trajectory.py:79-139`](../../../trajcast/data/trajectory.py#L79-L139),
[`trajcast/data/trajectory.py:553-630`](../../../trajcast/data/trajectory.py#L553-L630),
[`trajcast/data/trajectory.py:641-695`](../../../trajcast/data/trajectory.py#L641-L695).

The one-step model contract is

$$
F_\theta\big(\{\mathbf{r}_i\},\{\mathbf{v}_i\},\{z_i\}\big)
  = \big[\,\widehat{\Delta\mathbf{r}}_i,\; \hat{\mathbf{v}}_i\,\big]
  \in \mathbb{R}^{N\times 6},
$$

Input: `pos` `[N,3]`, `velocities` `[N,3]`, `atom_types` `[N,1]`; output: `target`
`[N,6]` with irreps `2x1o` (columns `0:3` are the normalized displacement and columns
`3:6` the normalized update velocity). The split is `[3, 3]` along the feature
dimension.
Code: [`trajcast/model/models.py:170-194`](../../../trajcast/model/models.py#L170-L194),
[`trajcast/model/models.py:51-65`](../../../trajcast/model/models.py#L51-L65),
[`trajcast/data/_types.py:58-61`](../../../trajcast/data/_types.py#L58-L61),
[`trajcast/model/forecast.py:552-566`](../../../trajcast/model/forecast.py#L552-L566).

### Embedding layers

The `_encoding` sequential of `EfficientTrajCastModel` runs `Normalization`,
`AtomTypeEncoding`, `EdgeLengthEncoding`, `VelocityNormEncoding`, `SHEdgeVectors`, and
`SHVelVectors` in that order.
Code: [`trajcast/model/models.py:286-295`](../../../trajcast/model/models.py#L286-L295).

#### Atom-type encoding

Each atom type index is mapped to a one-hot scalar vector:

$$
\mathbf{q}_i = \operatorname{onehot}(z_i; Z) \in \{0,1\}^{Z},
\qquad q_{i,b} = \delta_{b,z_i}, \quad b\in\{0,\dots,Z-1\}.
$$

Input: `atom_types` `z_i` `[N,1]` (integer indices); output: `atom_type_embedding`
`q_i` `[N,Z]` with irreps `Z x 0e`.
Code: [`trajcast/nn/_encoding.py:51-62`](../../../trajcast/nn/_encoding.py#L51-L62),
[`trajcast/model/models.py:234-238`](../../../trajcast/model/models.py#L234-L238).

#### Edge-length radial basis and cutoff

Edge lengths are expanded with trainable Bessel functions

$$
B_{ij,k} = \frac{2}{r_{\mathrm{cut}}}\,
\frac{\sin\!\left(\rho_k\, r_{ij} / r_{\mathrm{cut}}\right)}{r_{ij} + \epsilon},
\qquad k = 1,\dots,R_e,\; \epsilon = 10^{-5},
$$

where `rho_k` (`bessel_roots`) is initialized to `k*pi` and is a learnable parameter.
Input: `edge_lengths` `r_ij` `[M,1]`; output: Bessel basis `[M,R_e]`.
Code: [`trajcast/nn/_radial_basis.py:61-85`](../../../trajcast/nn/_radial_basis.py#L61-L85),
[`trajcast/model/models.py:239-252`](../../../trajcast/model/models.py#L239-L252).

The polynomial cutoff uses `x_ij = r_ij / r_cut`:

$$
f_{\mathrm{cut}}(r_{ij}) =
\left[
1 - \frac{(p+1)(p+2)}{2}x_{ij}^{p}
+ p(p+2)x_{ij}^{p+1}
- \frac{p(p+1)}{2}x_{ij}^{p+2}
\right]\mathbf{1}_{x_{ij}<1}.
$$

Input: `edge_lengths` `r_ij` `[M,1]` (and cutoff `r_cut`, power `p`); output: cutoff
factor `[M,1]`.
Code: [`trajcast/nn/_cutoff_functions.py:10-48`](../../../trajcast/nn/_cutoff_functions.py#L10-L48).

The edge-length embedding multiplies the basis by the cutoff:

$$
\mathbf{e}^{\mathrm{len}}_{ij} = f_{\mathrm{cut}}(r_{ij})\,\mathbf{B}_{ij}
  \in \mathbb{R}^{R_e}.
$$

Input: `edge_lengths` `[M,1]`; output: `edge_lengths_embedding` `[M,R_e]` with irreps
`R_e x 0e`.
Code: [`trajcast/nn/_encoding.py:97-106`](../../../trajcast/nn/_encoding.py#L97-L106),
[`trajcast/model/models.py:239-252`](../../../trajcast/model/models.py#L239-L252).

#### Velocity-magnitude encoding

The per-atom speed `v_i = ||v_i||_2` is expanded in `R_v` Gaussian functions placed on
`[0, v_max]`:

$$
\phi_m(v_i) = \frac{\sqrt{R_v}}{1.12}
\exp\!\left[-\left(\frac{v_i - c_m}{\Delta v}\right)^2\right],
\qquad
c_m = m\,\Delta v,
\qquad
\Delta v = \frac{v_{\max}}{R_v+1},
\qquad m = 1,\dots,R_v.
$$

Input: `velocities` `[N,3]` (norm taken in `ElementBasedNormEncoding.forward`); output:
Gaussian basis `[N,R_v]`.
Code: [`trajcast/nn/_encoding.py:165-172`](../../../trajcast/nn/_encoding.py#L165-L172),
[`trajcast/nn/_radial_basis.py:39-50`](../../../trajcast/nn/_radial_basis.py#L39-L50),
[`trajcast/model/models.py:254-268`](../../../trajcast/model/models.py#L254-L268).

A fully connected tensor product then mixes the Gaussian basis with the species one-hot
vector, using a learnable weight tensor `W_vel` of shape `[R_v,Z,R_v]` and e3nn path
normalization `1/sqrt(R_v*Z)`:

$$
\mathbf{u}_i
= \frac{1}{\sqrt{R_v Z}}
  \sum_{m=1}^{R_v}\sum_{b=1}^{Z}
  \mathbf{W}^{\mathrm{vel}}_{m,b,:}\,\phi_m(v_i)\,q_{i,b}
= \frac{1}{\sqrt{R_v Z}}
  \sum_{m=1}^{R_v}\mathbf{W}^{\mathrm{vel}}_{m,z_i,:}\,\phi_m(v_i)
\in \mathbb{R}^{R_v}.
$$

Input: Gaussian basis `[N,R_v]` (irreps `R_v x 0e`) and `atom_type_embedding` `[N,Z]`
(irreps `Z x 0e`); output: `velocities_norm_embedding` `u_i` `[N,R_v]` (irreps `R_v x
0e`). This implements the element-conditioned encoding of the paper's equation (1),
with the bilinear species/output indices of the implementation.
Code: [`trajcast/nn/_encoding.py:156-180`](../../../trajcast/nn/_encoding.py#L156-L180),
[`trajcast/model/models.py:254-268`](../../../trajcast/model/models.py#L254-L268).

#### Spherical harmonics of edge and velocity directions

Edge vectors and velocity vectors are projected onto the unit sphere and expanded in
spherical harmonics up to order `L`:

$$
\mathbf{Y}(\hat{\mathbf{x}})
= \bigoplus_{l=0}^{L}\mathbf{Y}^{(l)}(\hat{\mathbf{x}})
\in \mathbb{R}^{(L+1)^2},
\qquad
\text{irreps } \bigoplus_{l=0}^{L} 1\times(l,(-1)^l),
$$

using e3nn `spherical_harmonics(..., normalize=True, normalization="component")`, so that
`||Y(l)(x_hat)||_2^2 = 2l+1` for a unit vector. For `L=2` the irreps are
`1x0e+1x1o+1x2e` and the dimension is `9`.
Input (edge): `edge_vectors` `[M,3]`; output: `sh_embedding_edge_vectors`
`[M,(L+1)^2]`.
Input (velocity): `velocities` `[N,3]`; output: `sh_embedding_velocities`
`[N,(L+1)^2]`.
Code: [`trajcast/nn/_encoding.py:277-292`](../../../trajcast/nn/_encoding.py#L277-L292),
[`trajcast/model/models.py:269-284`](../../../trajcast/model/models.py#L269-L284).

### Initial node features and `LinearInit`

`EfficientTrajCastModel.forward` concatenates the species one-hot vector, the
element-based velocity-magnitude encoding, and the velocity spherical harmonics with the
`l=0` component removed:

$$
\mathbf{h}^{(0,\mathrm{raw})}_i
= \mathbf{q}_i \;\|\; \mathbf{u}_i \;\|\; \mathbf{Y}(\hat{\mathbf{v}}_i)_{1:}
\in \mathbb{R}^{\,Z + R_v + (L+1)^2 - 1}.
$$

Input: `atom_type_embedding` `[N,Z]` (irreps `Z x 0e`),
`velocities_norm_embedding` `[N,R_v]` (irreps `R_v x 0e`),
`sh_embedding_velocities` `[N,(L+1)^2]` (irreps
`1x0e+1x1o+...`); output: raw `node_features`
`[N, Z+R_v+(L+1)^2-1]` with irreps
`Z x 0e + R_v x 0e + sum_{l=1}^{L} 1 x (l,(-1)^l)`. For the reference configuration
(`Z=4`, `R_v=8`, `L=2`) this is `12x0e+1x1o+1x2e` with shape `[N,20]`. The `1:` slice
removes the `l=0` (`1x0e`) component.
Code: [`trajcast/model/models.py:175-186`](../../../trajcast/model/models.py#L175-L186),
[`trajcast/model/models.py:297-303`](../../../trajcast/model/models.py#L297-L303).

`LinearInit` then mixes feature channels of identical irreps into `C` channels per
spherical-harmonic irrep:

$$
\mathbf{h}^{(0)}_i
= \mathbf{W}^{(0)}_{\mathrm{init}}\,\mathbf{h}^{(0,\mathrm{raw})}_i
\in \mathbb{R}^{\,C(L+1)^2},
\qquad
\mathrm{irreps\ out} = \bigoplus_{l=0}^{L} C\times(l,(-1)^l).
$$

Input: raw `node_features`
`[N, Z+R_v+(L+1)^2-1]` (irreps
`Z x 0e + R_v x 0e + sum_{l=1}^{L} 1 x (l,(-1)^l)`); output: `node_features`
`[N, C(L+1)^2]` (irreps `C x 0e + C x 1o + C x 2e` for `L=2`; for the reference
configuration `[N,20] -> [N,576]`). The e3nn linear layer is block-diagonal per irrep
and has no bias.
Code: [`trajcast/model/models.py:305-318`](../../../trajcast/model/models.py#L305-L318),
[`trajcast/nn/_tensor_self_interactions.py:65-75`](../../../trajcast/nn/_tensor_self_interactions.py#L65-L75),
[`trajcast/nn/_wrapper_ops.py:190-229`](../../../trajcast/nn/_wrapper_ops.py#L190-L229).

</details>
