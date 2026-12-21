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

### Residual conditioned message-passing layer

`EfficientTrajCastModel` stacks `K = num_mp_layers` instances of
`ResidualConditionedMessagePassingLayer`. Every layer has the same structure. Layer `k`
(`k = 0,...,K-1`) consumes node features `h^(k)_i` with shape `[N,D_k]` and produces
`h^(k+1)_i` with shape `[N,D_out]`:

- `k=0`: `h^(0)_i` comes from `LinearInit`, with irreps
  `64x0e+64x1o+64x2e` and `D_0 = 576` for the reference configuration (`C=64`, `L=2`).
- `k>=1`: `h^(k)_i` is the previous layer output, with irreps
  `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e` and `D_k = 1152`.
- All layers output the same `D_out = 2C(L+1)^2` irreps
  `sum_{l=0}^{L} (C x lo + C x le)` (`[N,1152]` in the reference configuration).

The layer class is defined at
[`trajcast/nn/_message_passing.py:264-446`](../../../trajcast/nn/_message_passing.py#L264-L446),
and the stack is built at
[`trajcast/model/models.py:328-358`](../../../trajcast/model/models.py#L328-L358).

#### Edge weights and edge message

The edge-length embedding is passed through a per-edge MLP to produce the weights of
the edge depthwise tensor product:

$$
\mathbf{w}^{(k,e)}_{ij}
= \mathrm{MLP}^{(k)}_e\big(\mathbf{e}^{\mathrm{len}}_{ij}\big)
\in \mathbb{R}^{P^{(k)}_e},
\qquad
P^{(k)}_e = C \, N^{(k)}_{\mathrm{paths},e}.
$$

Input: `edge_lengths_embedding` `[M,R_e]`; output: weights `[M,P_e]`. The MLP is a
`FullyConnectedNet` `[R_e, 64, 64, 64, P_e]` with `SiLU` activations in the reference
configuration (from `edge_mlp_kwargs`). For the reference configuration (`L=2`),
layer 0 has 15 CG paths so `P_e = 960`, while layers `k>=1` have 30 CG paths so
`P_e = 1920`.
Code: [`trajcast/nn/_message_passing.py:394`](../../../trajcast/nn/_message_passing.py#L394),
[`trajcast/nn/_message_passing.py:106-111`](../../../trajcast/nn/_message_passing.py#L106-L111),
[`trajcast/utils/misc.py:450-467`](../../../trajcast/utils/misc.py#L450-L467),
[`trajcast/nn/_message_passing.py:95-102`](../../../trajcast/nn/_message_passing.py#L95-L102).

The depthwise tensor product builds the directed edge messages from sender node
features and edge spherical harmonics (**j is the neighbor and i is the destination**):

$$
\mathbf{m}^{(k)}_{ij}
= \mathrm{DTP}^{(k)}_e\big(
    \mathbf{h}^{(k)}_j,\;
    \mathbf{Y}(\hat{\mathbf{r}}_{ij});\;
    \mathbf{w}^{(k,e)}_{ij}
  \big)
\in \mathbb{R}^{D^{(k)}_{m,e}}.
$$

Input: sender node features `[M,D_k]`, edge spherical harmonics `[M,(L+1)^2]`,
weights `[M,P_e]`; output: messages `[M,D^(k)_m,e]` (reference: `[M,3264]` layer 0,
`[M,6528]` layers `k>=1`).
Code: [`trajcast/nn/_message_passing.py:398-411`](../../../trajcast/nn/_message_passing.py#L398-L411),
[`trajcast/nn/_tensor_cross_interactions.py:18-64`](../../../trajcast/nn/_tensor_cross_interactions.py#L18-L64),
[`trajcast/nn/_wrapper_ops.py:232-279`](../../../trajcast/nn/_wrapper_ops.py#L232-L279).

Componentwise, for a path `p` from input irrep `(l_1,p_1)` (node features, channel
`u=1,...,C`) and `(l_2,p_2)` (edge spherical harmonics, multiplicity 1) to output
`(l_3,p_3)` with `|l_1-l_2| <= l_3 <= l_1+l_2`, `l_3 <= L`, and `p_3 = p_1 p_2`:

$$
\big[\mathbf{m}^{(k)}_{ij}\big]_{p,u,m_3}
= \sqrt{2l_3+1}
\sum_{m_1=-l_1}^{l_1}\sum_{m_2=-l_2}^{l_2}
C^{l_3 m_3}_{l_1 m_1\,l_2 m_2}\;
w^{(k,e)}_{ij,p,u}\;
\big[\mathbf{h}^{(k)}_j\big]_{(l_1,p_1),u,m_1}\;
\big[\mathbf{Y}(\hat{\mathbf{r}}_{ij})\big]_{(l_2,p_2),1,m_2},
$$

where `C^{...}` is the Clebsch-Gordan coefficient and `sqrt(2l_3+1)` is e3nn's
component-normalization path weight for a single path per output entry. Inputs:
node features selected by sender indices `[M,D_k]`, edge spherical harmonics
`[M,(L+1)^2]`, weights `[M,P_e]`; output: messages `[M,D^(k)_m,e]`. For the reference
configuration, `D_m,e = 3264` for layer 0 and `D_m,e = 6528` for layers `k>=1`.
Code: [`trajcast/nn/_message_passing.py:398-411`](../../../trajcast/nn/_message_passing.py#L398-L411),
[`trajcast/nn/_tensor_cross_interactions.py:18-64`](../../../trajcast/nn/_tensor_cross_interactions.py#L18-L64),
[`trajcast/nn/_wrapper_ops.py:232-279`](../../../trajcast/nn/_wrapper_ops.py#L232-L279).

#### Pooling and linear contraction

Messages are summed over incoming neighbors and divided by `N_bar = avg_num_neighbors`:

$$
\mathbf{m}^{(k)}_i
= \frac{1}{\bar{N}}\sum_{j\in\mathcal{N}(i)}\mathbf{m}^{(k)}_{ij}
\in \mathbb{R}^{D^{(k)}_{m,e}}.
$$

Input: messages `[M,D^(k)_m,e]`, receiver indices `[M]`; output: pooled messages
`[N,D^(k)_m,e]`.
Code: [`trajcast/nn/_message_passing.py:413-419`](../../../trajcast/nn/_message_passing.py#L413-L419).

A block-diagonal linear contraction then maps the pooled message to the target layer
irreps that are reachable from the edge tensor product:

$$
\mathbf{z}^{(k)}_i
= \mathbf{W}^{(k)}_{\mathrm{contract}}\,\mathbf{m}^{(k)}_i
\in \mathbb{R}^{D^{(k)}_c}.
$$

Input: pooled messages `[N,D^(k)_m,e]`; output: contracted messages `[N,D^(k)_c]`.
For the reference configuration, layer 0 has output irreps
`64x0e+64x1o+64x1e+64x2o+64x2e` (`[N,1088]`; the unreachable `0o` irrep is excluded),
while layers `k>=1` use all six irreps and `[N,1152]`.
Code: [`trajcast/nn/_message_passing.py:292-303`](../../../trajcast/nn/_message_passing.py#L292-L303),
[`trajcast/nn/_message_passing.py:421`](../../../trajcast/nn/_message_passing.py#L421),
[`trajcast/nn/_wrapper_ops.py:190-229`](../../../trajcast/nn/_wrapper_ops.py#L190-L229).

#### Velocity conditioning

The velocity-norm embedding produces the weights of the second depthwise tensor
product:

$$
\mathbf{w}^{(k,v)}_i
= \mathrm{MLP}^{(k)}_v(\mathbf{u}_i)
\in \mathbb{R}^{P^{(k)}_v},
\qquad
P^{(k)}_v = C \, N^{(k)}_{\mathrm{paths},v}.
$$

Input: `velocities_norm_embedding` `[N,R_v]`; output: per-node weights
`[N,P_v]`. The MLP is `[R_v, 64, 64, 64, P_v]` with `SiLU` in the reference
configuration. For `L=2`, layer 0 has 27 paths (`P_v = 1728`), layers `k>=1` have
30 paths (`P_v = 1920`).
Code: [`trajcast/nn/_message_passing.py:424`](../../../trajcast/nn/_message_passing.py#L424),
[`trajcast/nn/_message_passing.py:316-321`](../../../trajcast/nn/_message_passing.py#L316-L321),
[`trajcast/utils/misc.py:450-467`](../../../trajcast/utils/misc.py#L450-L467),
[`trajcast/nn/_message_passing.py:306-313`](../../../trajcast/nn/_message_passing.py#L306-L313).

The contracted messages are combined with the velocity spherical harmonics:

$$
\boldsymbol{\epsilon}^{(k)}_i
= \mathrm{DTP}^{(k)}_v\big(
    \mathbf{z}^{(k)}_i,\;
    \mathbf{Y}(\hat{\mathbf{v}}_i);\;
    \mathbf{w}^{(k,v)}_i
  \big)
\in \mathbb{R}^{D^{(k)}_v}.
$$

This uses the same depthwise Clebsch-Gordan tensor-product rule as the edge message,
with input irrep set `linear_contract_out` and multiplicity `C`. Inputs: contracted
messages `[N,D^(k)_c]`, velocity spherical harmonics `[N,(L+1)^2]`, weights
`[N,P_v]`; output: `[N,D^(k)_v]`. For the reference configuration, `D_v = 5952` for
layer 0 and `D_v = 6528` for layers `k>=1`.
Code: [`trajcast/nn/_message_passing.py:424-428`](../../../trajcast/nn/_message_passing.py#L424-L428),
[`trajcast/nn/_tensor_cross_interactions.py:18-64`](../../../trajcast/nn/_tensor_cross_interactions.py#L18-L64).

#### Linear update and gated non-linearity

A linear update maps the velocity-conditioned message to the gate input irreps:

$$
\tilde{\mathbf{y}}^{(k)}_i
= \mathbf{W}^{(k)}_{\mathrm{upd}}\,\boldsymbol{\epsilon}^{(k)}_i
\in \mathbb{R}^{D_{\mathrm{upd}}},
\qquad
D_{\mathrm{upd}} = 2CL + 2C + 2C\sum_{l=1}^{L}(2l+1).
$$

Input: `[N,D^(k)_v]`; output: `[N,D_upd]`. For `L=2`, `C=64`, the output irreps are
`64x0o+320x0e+64x1o+64x1e+64x2o+64x2e` (`D_upd = 1408`), containing `2CL = 256` gate
scalars, `C` odd scalar pass-through channels, `C` even scalar pass-through channels,
and `2CL = 256` gated irrep channels (`C x lo + C x le` for `l=1,2`).
Code: [`trajcast/nn/_message_passing.py:338-353`](../../../trajcast/nn/_message_passing.py#L338-L353),
[`trajcast/nn/_message_passing.py:363-367`](../../../trajcast/nn/_message_passing.py#L363-L367),
[`trajcast/nn/_message_passing.py:431`](../../../trajcast/nn/_message_passing.py#L431),
[`trajcast/utils/misc.py:258-360`](../../../trajcast/utils/misc.py#L258-L360).

Write `y_tilde = (s^(k)_{0o}, s^(k)_{0e}, g^(k), z^(k,gated))`, where the scalar
pass-through channels have length `C` each, the gates `g^(k)_i` have length `2CL`, and
`z^(k,gated)` contains `2CL` higher-order irrep channel vectors. The gated
non-linearity applies scalar activations and multiplies every gated irrep channel by an
activated gate scalar:

$$
\mathbf{a}^{(k)}_i
= \Big(
   \phi_{0o}\big(\mathbf{s}^{(k)}_{i,0o}\big),\;
   \phi_{0e}\big(\mathbf{s}^{(k)}_{i,0e}\big),\;
   \big\{\,\sigma\big(g^{(k)}_{i,a}\big)\,
      \mathbf{z}^{(k,\mathrm{gated})}_{i,a}\,\big\}_{a=1}^{2CL}
 \Big)
\in \mathbb{R}^{D_{\mathrm{out}}}.
$$

Input: `[N,D_upd]`; output: `[N,D_out]`. In the reference configuration
`phi_0o = tanh`, `phi_0e = SiLU`, `sigma = SiLU` (from `nl_gate_kwargs`), and output
irreps are `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e` (`[N,1152]`). The scalar-only
irreps are passed through their activations; each of the `2CL` gate scalars scales the
corresponding higher-order irrep channel vector equivariantly.
Code: [`trajcast/nn/_message_passing.py:381-390`](../../../trajcast/nn/_message_passing.py#L381-L390),
[`trajcast/nn/_message_passing.py:431-441`](../../../trajcast/nn/_message_passing.py#L431-L441),
[`trajcast/nn/_non_linearity.py:134-153`](../../../trajcast/nn/_non_linearity.py#L134-L153),
[`trajcast/nn/_wrapper_ops.py:328-371`](../../../trajcast/nn/_wrapper_ops.py#L328-L371).

#### Species-conditioned residual and layer update

The residual path applies a fully connected tensor product of the previous node
features with the species one-hot vector:

$$
\mathbf{r}^{(k)}_i
= \mathrm{FCTP}^{(k)}_{\mathrm{res}}\big(\mathbf{h}^{(k)}_i,\mathbf{q}_i\big)
\in \mathbb{R}^{D_{\mathrm{out}}}.
$$

Input: `node_features` `[N,D_k]` and `atom_type_embedding` `[N,Z]`; output:
residual `[N,D_out]` (reference `[N,1152]`).
Code: [`trajcast/nn/_message_passing.py:371-378`](../../../trajcast/nn/_message_passing.py#L371-L378),
[`trajcast/nn/_message_passing.py:434-437`](../../../trajcast/nn/_message_passing.py#L434-L437),
[`trajcast/nn/_wrapper_ops.py:282-325`](../../../trajcast/nn/_wrapper_ops.py#L282-L325).

For every output irrep `(l,p)` and channel `u=1,...,C`:

$$
\big[\mathbf{r}^{(k)}_i\big]_{(l,p),u,m}
= \sqrt{\frac{2l+1}{C\,Z}}
\sum_{v=1}^{C}\sum_{b=1}^{Z}
\mathcal{W}^{(k,l,p)}_{v,b,u}\,
\big[\mathbf{h}^{(k)}_i\big]_{(l,p),v,m}\,q_{i,b},
$$

where the weight tensor has shape `[C,Z,C]` per reachable output irrep (e3nn
fully-connected tensor product; for layer 0, output irreps not reachable from the
initial `0e/1o/2e` input irreps are zero). Input: `node_features` `[N,D_k]` and
`atom_type_embedding` `[N,Z]`; output: residual `[N,D_out]`. For the reference
configuration, layer 0 has 3 reachable paths and `49152` weights; later layers have 6
paths and `98304` weights.
Code: [`trajcast/nn/_message_passing.py:371-378`](../../../trajcast/nn/_message_passing.py#L371-L378),
[`trajcast/nn/_message_passing.py:434-437`](../../../trajcast/nn/_message_passing.py#L434-L437),
[`trajcast/nn/_wrapper_ops.py:282-325`](../../../trajcast/nn/_wrapper_ops.py#L282-L325).

Finally, the gated update and the species residual are added and the result is divided
by `sqrt(2)`:

$$
\mathbf{h}^{(k+1)}_i
= \frac{1}{\sqrt{2}}\big(
    \mathbf{a}^{(k)}_i + \mathbf{r}^{(k)}_i
  \big)
\in \mathbb{R}^{D_{\mathrm{out}}}.
$$

Input: gated update `[N,D_out]` and residual `[N,D_out]`; output: next
`node_features` `[N,D_out]` (reference `[N,1152]`).
Code: [`trajcast/nn/_message_passing.py:439-444`](../../../trajcast/nn/_message_passing.py#L439-L444).

### Readout and momentum conservation

#### Readout linear layers

After the last message-passing layer, the final node features
`h^(K)_i` (`[N,1152]` for the reference configuration) are compressed to `C/4`
vector channels (`(C/4) x 1o`), keeping only the vector (`1o`) block of the final
features:

$$
\mathbf{c}_i
= \mathbf{W}_{\mathrm{comp}}\,\big[\mathbf{h}^{(K)}_i\big]_{1o}
\in \mathbb{R}^{3C/4},
\qquad
\mathrm{irreps\ out} = (C/4)\times 1o.
$$

Input: `node_features` `[N,2C(L+1)^2]` (reference `[N,1152]`, irreps
`64x0o+64x0e+64x1o+64x1e+64x2o+64x2e`); output: compressed feature `[N,3C/4]`
(reference `[N,48]`, irreps `16x1o`).
Code: [`trajcast/model/models.py:360-369`](../../../trajcast/model/models.py#L360-L369),
[`trajcast/nn/_tensor_self_interactions.py:65-75`](../../../trajcast/nn/_tensor_self_interactions.py#L65-L75),
[`trajcast/nn/_wrapper_ops.py:190-229`](../../../trajcast/nn/_wrapper_ops.py#L190-L229).

The readout linear layer maps the compressed vector channels to the two predicted
vector fields:

$$
\mathbf{y}^{\mathrm{pred}}_i
= \mathbf{W}_{\mathrm{readout}}\,\mathbf{c}_i
= \big[\,\widehat{\Delta\mathbf{r}}_i,\; \hat{\mathbf{v}}_i\,\big]
\in \mathbb{R}^{6},
\qquad
\mathrm{irreps\ out} = 2\times 1o.
$$

Input: compressed feature `[N,3C/4]` (reference `[N,48]`, irreps `16x1o`); output:
`target` `[N,6]` (irreps `2x1o`: first three columns are normalized displacement,
last three are normalized update velocity).
Code: [`trajcast/model/models.py:371-377`](../../../trajcast/model/models.py#L371-L377),
[`trajcast/model/models.py:51-65`](../../../trajcast/model/models.py#L51-L65),
[`trajcast/data/_types.py:58-61`](../../../trajcast/data/_types.py#L58-L61),
[`trajcast/model/forecast.py:556-566`](../../../trajcast/model/forecast.py#L556-L566).

#### Momentum conservation

`ConservationLayer` is constructed with `disp_norm_const = s_d` and
`vel_norm_const = s_v` (from `rms_targets`), optional `conserve_ang_mom`, and optional
`net_lin_mom` / `net_ang_mom` buffers (shape `[3]` when set, empty otherwise). It first
restores physical velocity units from the normalized velocity prediction:

$$
\tilde{\mathbf{v}}_i = s_v\,\hat{\mathbf{v}}_i \in \mathbb{R}^{3}.
$$

Input: normalized velocity `[N,3]`; output: physical-unit velocity `[N,3]`.
Code: [`trajcast/nn/modules.py:97-110`](../../../trajcast/nn/modules.py#L97-L110),
[`trajcast/nn/modules.py:251-255`](../../../trajcast/nn/modules.py#L251-L255),
[`trajcast/model/models.py:379-392`](../../../trajcast/model/models.py#L379-L392).

Linear momentum and center-of-mass displacement are corrected per graph:

$$
\begin{aligned}
\mathbf{P}^{\mathrm{out}} &= \sum_i m_i \tilde{\mathbf{v}}_i, &
\mathbf{P}^{\mathrm{in}} &=
\begin{cases}
\text{net\_lin\_mom}, & \text{if buffer is non-empty},\\
\sum_i m_i \mathbf{v}_i, & \text{otherwise},
\end{cases}\\
\Delta\mathbf{v}_{\mathrm{lin}} &= \frac{\mathbf{P}^{\mathrm{in}}-\mathbf{P}^{\mathrm{out}}}{M_{\mathrm{tot}}}, &
\mathbf{v}^{\mathrm{lin}}_i &= \tilde{\mathbf{v}}_i + \Delta\mathbf{v}_{\mathrm{lin}},\\
\widehat{\Delta\mathbf{r}}_i &\leftarrow \widehat{\Delta\mathbf{r}}_i
- \frac{1}{M_{\mathrm{tot}}}\sum_j m_j \widehat{\Delta\mathbf{r}}_j
\quad\text{if }\mathbf{P}^{\mathrm{in}}=\mathbf{0}.
\end{aligned}
$$

Input: unnormalized velocity `[N,3]`, input velocity `v_i` `[N,3]`, masses `m_i`
`[N,1]`, total mass per graph, optional net momentum `[3]`; output: corrected
velocity `[N,3]` and corrected normalized displacement `[N,3]`. In batched mode the
sums use `data.batch` scatter sums per graph and `data.ptr` sizes from the total-mass
batch vector.
Code: [`trajcast/nn/modules.py:247-303`](../../../trajcast/nn/modules.py#L247-L303)
(batch branch 256-282, single-graph branch 283-301), and
[`trajcast/data/atomic_graph.py:149-155`](../../../trajcast/data/atomic_graph.py#L149-L155)
for input graph fields.

If `conserve_ang_mom` is enabled, positions are first advanced with the normalized
displacement and angular momentum is conserved about the new center of mass:

$$
\begin{aligned}
\mathbf{r}'_i &= \mathbf{r}_i + s_d\,\widehat{\Delta\mathbf{r}}_i, &
\mathbf{r}'_{\mathrm{COM}} &= \frac{\sum_j m_j \mathbf{r}'_j}{M_{\mathrm{tot}}}, &
\mathbf{d}_i &= \mathbf{r}'_i - \mathbf{r}'_{\mathrm{COM}},\\
\mathbf{L}^{\mathrm{out}} &= \sum_i \mathbf{d}_i \times (m_i \mathbf{v}^{\mathrm{lin}}_i), &
\mathbf{L}^{\mathrm{in}} &=
\begin{cases}
\text{net\_ang\_mom}, & \text{if buffer is non-empty},\\
\sum_i (\mathbf{r}_i-\mathbf{r}_{\mathrm{COM}})\times(m_i\mathbf{v}_i), & \text{otherwise},
\end{cases}\\
\mathbf{I} &= \sum_i m_i\big(\lVert\mathbf{d}_i\rVert_2^2\,\mathbf{I}_3 - \mathbf{d}_i\mathbf{d}_i^\top\big), &
\boldsymbol{\omega} &= \mathbf{I}^{-1}(\mathbf{L}^{\mathrm{in}}-\mathbf{L}^{\mathrm{out}}), &
\Delta\mathbf{v}^{\mathrm{ang}}_i &= \boldsymbol{\omega}\times\mathbf{d}_i,\\
\mathbf{v}''_i &= \mathbf{v}^{\mathrm{lin}}_i + \Delta\mathbf{v}^{\mathrm{ang}}_i.
\end{aligned}
$$

Input: positions `[N,3]`, corrected normalized displacement `[N,3]`, corrected velocity
`[N,3]`, input velocities `[N,3]`, masses `[N,1]`, optional net angular momentum `[3]`;
intermediate shapes: `r'_i`, `d_i`, `v''_i` `[N,3]`, `L_out`, `L_in`, `omega`
`[B,3]` (or `[3]` for a single graph), `I` `[B,3,3]` (or `[3,3]`); output: final
physical velocity `[N,3]`.
Code: [`trajcast/nn/modules.py:131-245`](../../../trajcast/nn/modules.py#L131-L245)
(batch branch 156-221, single-graph branch 222-243),
[`trajcast/utils/atomic_computes.py:202-231`](../../../trajcast/utils/atomic_computes.py#L202-L231).

Finally the corrected velocity is converted back to normalized units (always divided
by `s_v`; the displacement slice remains normalized):

$$
\mathbf{v}^{\mathrm{out}}_i = \frac{\mathbf{v}''_i}{s_v}
\quad\text{(or }\frac{\mathbf{v}^{\mathrm{lin}}_i}{s_v}\text{ if angular conservation is off)},
\qquad
\mathrm{target}_i = \big[\,\widehat{\Delta\mathbf{r}}^{\mathrm{corr}}_i,\;\mathbf{v}^{\mathrm{out}}_i\,\big].
$$

Input: final physical velocity `[N,3]` and corrected normalized displacement `[N,3]`;
output: `target` `[N,6]` with irreps `2x1o`.
Code: [`trajcast/nn/modules.py:119-129`](../../../trajcast/nn/modules.py#L119-L129),
[`trajcast/model/models.py:190-194`](../../../trajcast/model/models.py#L190-L194).

### Training objective

The training targets are computed from consecutive frames separated by `time_step`
frames (or `time_step_in_fs` converted using the trajectory frame interval):

$$
\Delta\mathbf{r}_i(t)
= \mathbf{r}_i(t+\Delta t)-\mathbf{r}_i(t)
\in \mathbb{R}^{3},
\qquad
\mathbf{v}'_i(t)
= \mathbf{v}_i(t+\Delta t)
\in \mathbb{R}^{3}.
$$

Input: positions and velocities for consecutive frames (`[N,3]` per field per frame);
output graph fields `displacements` `[N,3]` and `update_velocities` `[N,3]`. For
periodic systems, `compute_atomic_displacement_vectors` aligns displacements with the
lattice using `align_vectors_with_periodicity`.
Code: [`trajcast/data/trajectory.py:79-139`](../../../trajcast/data/trajectory.py#L79-L139),
[`trajcast/data/trajectory.py:596-618`](../../../trajcast/data/trajectory.py#L596-L618),
[`trajcast/data/trajectory.py:641-695`](../../../trajcast/data/trajectory.py#L641-L695).

The model normalizes both targets (via `NormalizationLayer` at the start of
`_encoding`) and predictions, and `Trainer` compares the normalized predicted
`target` `[N,6]` against the normalized reference fields. For the main MSE objective,
`MultiobjectiveLoss` computes

$$
\mathcal{L}
= \sum_{f\in\{d,v\}} w_f\,
\frac{1}{3N}\sum_{i=1}^{N}\sum_{\alpha=1}^{3}
\left(
  \big[\widehat{\mathbf{y}}^{\mathrm{pred}}_i\big]_{f,\alpha}
  - \big[\widehat{\mathbf{y}}^{\mathrm{ref}}_i\big]_{f,\alpha}
\right)^2,
\qquad
w_f = \frac{e^{a_f}}{\sum_{g\in\{d,v\}} e^{a_g}},
$$

where `a_f` is `raw_weights` (fixed to `1` for each field when
`learnable_weights=False`, giving `w_f = 1/2`; the paper's equation (8) uses
$\lambda_d=\lambda_v=0.5$). The `main_loss` option can also be `mae` (absolute value
instead of square); optional cross-angle and cosine-similarity terms exist in
`MultiobjectiveLoss` but are not enabled in the standard training configuration.
Input: predicted `target` `[N,6]` split into two `[N,3]` fields and reference
`displacements`/`update_velocities` `[N,3]` fields (normalized); output: scalar loss.
Code: [`trajcast/model/losses.py:124-215`](../../../trajcast/model/losses.py#L124-L215),
[`trajcast/model/training.py:273-324`](../../../trajcast/model/training.py#L273-L324),
[`trajcast/model/models.py:226-232`](../../../trajcast/model/models.py#L226-L232).
Paper: [Eq. (8), parsed paper line 360](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L360).

### Autoregressive rollout

`Forecast._make_timestep` calls the model, splits `target` into `[3, 3]`, and rescales
with the model's stored `rms_targets` (`disp_scale = s_d`, `vel_scale = s_v`):

$$
\mathbf{r}_i(t+\Delta t)
= \mathbf{r}_i(t) + s_d\,\widehat{\Delta\mathbf{r}}_i,
\qquad
\mathbf{v}_i(t+\Delta t)
= s_v\,\hat{\mathbf{v}}_i.
$$

Input: model `target` `[N,6]`, positions `[N,3]`, scales `s_d`, `s_v`; output:
updated positions `[N,3]` and velocities `[N,3]`. Positions are wrapped into the
periodic box; optional momentum removal (`ZeroMomentum`) and neighbor-list rebuild
(`update_edge_index`) follow before the next step.
Code: [`trajcast/model/forecast.py:282-286`](../../../trajcast/model/forecast.py#L282-L286),
[`trajcast/model/forecast.py:552-579`](../../../trajcast/model/forecast.py#L552-L579),
[`trajcast/model/forecast.py:499-528`](../../../trajcast/model/forecast.py#L499-L528).

When the canonical-sampling (CSVR) thermostat is enabled (`nvt`), it rescales all
velocities by `alpha` after each model step:

$$
\begin{aligned}
c_1 &= e^{-\Delta t/\tau}, &
c_2 &= \frac{(1-c_1)\,K_{\mathrm{target}}}{K_{\mathrm{current}}\,N_{\mathrm{dof}}},\\
\alpha &= \sqrt{c_1 + c_2(R_1^2+R_2) + 2R_1\sqrt{c_1 c_2}}, &
\mathbf{v}_i &\leftarrow \alpha\,\mathbf{v}_i,
\end{aligned}
$$

where $\tau$ is the damping/relaxation time, $K_{\mathrm{current}}$ is the current
kinetic energy in energy units (`0.5 * sum_i m_i ||v_i||^2` times `conv_fac`),
$K_{\mathrm{target}} = \frac12 N_{\mathrm{dof}}k_B T_{\mathrm{target}}$ with
$N_{\mathrm{dof}} = 3N - n_{\mathrm{extra}}$, $R_1\sim\mathcal N(0,1)$, and $R_2$ is
the sum of squares of $N_{\mathrm{dof}}-1$ standard normals (sampled from a Gamma
distribution in the implementation). Input: velocities `[N,3]`, masses `[N,1]`,
target temperature (constant or ramp), timestep and damping; output: rescaled
velocities `[N,3]` with scalar `alpha`.
Code: [`trajcast/model/forecast_tools/_thermostat.py:66-111`](../../../trajcast/model/forecast_tools/_thermostat.py#L66-L111),
[`trajcast/model/forecast_tools/_temperature.py:11-69`](../../../trajcast/model/forecast_tools/_temperature.py#L11-L69).

### Model variants and paper-to-code map

`EfficientTrajCastModel` (`trajcast/model/models.py:109-407`) is the architecture
described above and is the model selected in
`examples/training/training.ipynb` and `examples/inference/forecasting.ipynb`. Its
conservation layer is applied outside the `_int_out` sequential
(`models.py:170-194`), and its compression output is `(C/4) x 1o`
(`models.py:360-369`).

The other model classes in `trajcast/model/models.py` differ as follows:

| Class | Key differences from `EfficientTrajCastModel` | Code |
|---|---|---|
| `TrajCastModel` | initial node features are species-only scalars `C x 0e` (via `LinearTensorMixer` on `atom_type_embedding`); first layer is `ConditionedMessagePassingLayer` (no species residual); subsequent layers are `ResidualConditionedMessagePassingLayer`; compression output is `(C/4) x 0e + (C/4) x 1o`; `ConservationLayer` is inside the `layers` sequential | [`models.py:410-691`](../../../trajcast/model/models.py#L410-L691), [`_message_passing.py:118-260`](../../../trajcast/nn/_message_passing.py#L118-L260) |
| `FlexibleModel` | builds a `Sequential` from an explicit layer-name config; supports arbitrary ordering of encoding/message-passing/normalization/conservation/timestep/conditioning layers | [`models.py:694-737`](../../../trajcast/model/models.py#L694-L737) |

`TrajCastModel` is selected by `tests/unit/model/data/config_train_trajcast.yaml`
(`model_type: TrajCast`) and is available in `Forecast._model_types` as `"TrajCast"`
(`forecast.py:83-87`). `FlexibleModel` is selected when `model_type` is absent or
`"Flexible"` (`training.py:123-186`). `TimestepEncoding` and
`ForecastHorizonConditioning` exist in `trajcast/nn/_encoding.py` and
`trajcast/nn/modules.py` but are not instantiated by `EfficientTrajCastModel`.

Paper-to-code correspondence (paper text in
`/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast/paper/trajcast_parsed/trajcast.md`):

| Paper item | Code location |
|---|---|
| Eq. (1), element-based velocity Gaussian encoding ([paper line 66](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L66)) | [`trajcast/nn/_encoding.py:165-180`](../../../trajcast/nn/_encoding.py#L165-L180), [`trajcast/model/models.py:254-268`](../../../trajcast/model/models.py#L254-L268) |
| Eq. (2), edge Clebsch-Gordan message with edge-length MLP ([paper line 74](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L74)) | [`trajcast/nn/_message_passing.py:394-419`](../../../trajcast/nn/_message_passing.py#L394-L419), [`trajcast/nn/_tensor_cross_interactions.py:18-106`](../../../trajcast/nn/_tensor_cross_interactions.py#L18-L106) |
| Eq. (3), velocity-conditioned CG message ([paper line 97](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L97)) | [`trajcast/nn/_message_passing.py:424-428`](../../../trajcast/nn/_message_passing.py#L424-L428), [`trajcast/nn/_tensor_cross_interactions.py:18-106`](../../../trajcast/nn/_tensor_cross_interactions.py#L18-L106) |
| Eq. (8), weighted MSE loss ([paper line 360](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L360)) | [`trajcast/model/losses.py:124-215`](../../../trajcast/model/losses.py#L124-L215), [`trajcast/model/training.py:273-324`](../../../trajcast/model/training.py#L273-L324) |
| Autoregressive workflow and thermostat ([paper lines 59-111](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L59-L111), [369-380](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L369-L380)) | [`trajcast/model/forecast.py:552-579`](../../../trajcast/model/forecast.py#L552-L579), [`trajcast/model/forecast_tools/_thermostat.py:66-111`](../../../trajcast/model/forecast_tools/_thermostat.py#L66-L111) |
| Model size and hyperparameters ([paper lines 337-367](../../../../trajcast/paper/trajcast_parsed/trajcast.md#L337-L367); paper uses 4 MP layers, code uses configurable `num_mp_layers`) | [`trajcast/model/models.py:109-407`](../../../trajcast/model/models.py#L109-L407), example config `tests/unit/model/data/config_train_trajcast.yaml` |

The `o3_backend="cueq"` option uses the same mathematical model and only changes the
tensor layout/backend; when enabled, `EfficientTrajCastModel.forward` transposes the
output with `self._transpose_output` (`models.py:190-191`), and the wrapped operations
are in `trajcast/nn/_wrapper_ops.py:168-371`. Cuequivariance was unavailable when the
shape probe was run, so all verified shapes use `o3_backend="e3nn"`.

### Information flow

The diagram follows only input features and learnable embeddings, vectors, and
features. Intermediate quantities such as tensor-product weights, pooled messages,
gate scalars, and residuals are omitted; arrow labels give the processing that
produces the target feature from its inputs. The message tensor `m_ij`/`m_i` is an
intermediate per-layer feature and is not listed; the `m` in the input graph is the
atomic mass field used only by the conservation layer.

```mermaid
flowchart TB
  subgraph INPUT["Input features"]
    POS["positions r"]
    EDGE["edge_index, shifts"]
    Z["atom types z"]
    V["velocities v"]
    MASS["atomic masses"]
  end

  subgraph EMBED["Embeddings, vectors, and features"]
    RIJ["edge_vectors r_ij"]
    RLEN["edge_lengths r_ij"]
    Q["atom_type_embedding q"]
    ELEN["edge_lengths_embedding e_len"]
    SHEDGE["sh_embedding_edge_vectors Y(r_hat)"]
    UVEL["velocities_norm_embedding u"]
    SHVEL["sh_embedding_velocities Y(v_hat)"]
    HRAW["raw node_features h_raw"]
    H0["node_features h^(0)"]
    HK["node_features h^(K)"]
    C["compressed feature c"]
    TARGET["target: displacement and velocity"]
    OUT["corrected target"]
  end

  MP["ResidualConditionedMessagePassingLayer (K layers)"]
  CONS["ConservationLayer"]

  POS -->|"r_ij = r_j - r_i + shift"| RIJ
  EDGE -->|"r_ij = r_j - r_i + shift"| RIJ
  RIJ -->|"r_len = L2_norm(r_ij)"| RLEN
  RLEN -->|"e_len = Bessel(r_len) * polynomial_cutoff(r_len)"| ELEN
  RIJ -->|"Y_edge = spherical_harmonics(r_hat)"| SHEDGE
  Z -->|"q = one_hot(z)"| Q
  V -->|"u = FCTP(phi_Gaussian(norm(v)), q)"| UVEL
  Q -->|"species weights"| UVEL
  V -->|"Y_vel = spherical_harmonics(v_hat)"| SHVEL
  Q -->|"concatenate"| HRAW
  UVEL -->|"concatenate"| HRAW
  SHVEL -->|"concatenate (drop l=0)"| HRAW
  HRAW -->|"h0 = LinearInit(h_raw)"| H0
  H0 --> MP
  ELEN --> MP
  SHEDGE --> MP
  UVEL --> MP
  SHVEL --> MP
  Q --> MP
  MP -->|"h^(K) = MP_layers(h^(0), e_len, Y_edge, u, Y_vel, q)"| HK
  HK -->|"c = LinearCompression(h^(K))"| C
  C -->|"target = LinearReadOut(c)"| TARGET
  TARGET --> CONS
  POS --> CONS
  V --> CONS
  MASS --> CONS
  CONS -->|"out = ConservationLayer(target, r, v, atomic masses)"| OUT
```

#### Internal information flow of each message-passing layer

The diagram below shows the feature-level flow inside one
`ResidualConditionedMessagePassingLayer`; the same internal flow applies to every
layer `k = 0,...,K-1`. Only feature tensors and their processing are shown: the
per-edge messages `m_ij` and pooled node messages `m_i` are internal layer features,
while tensor-product weights, gate scalars, and other constants are folded into the
arrow labels. Layer 0 starts from `h^(0)` with irreps `64x0e+64x1o+64x2e`
(`[N,576]`); layers `k>=1` start and end with all six irreps (`[N,1152]`).

```mermaid
flowchart TB
  subgraph IN["Features entering layer k"]
    HK_IN["node_features h^(k)"]
    ELEN["edge_lengths_embedding e_len"]
    SHEDGE["sh_embedding_edge_vectors Y(r_hat)"]
    UVEL["velocities_norm_embedding u"]
    SHVEL["sh_embedding_velocities Y(v_hat)"]
    Q["atom_type_embedding q"]
  end

  subgraph MID["Internal layer features"]
    MIJ["edge messages m^(k)_ij"]
    MI["pooled messages m^(k)_i"]
    ZI["contracted messages z^(k)_i"]
    EPS["velocity-conditioned messages epsilon^(k)_i"]
    A["gated node features a^(k)_i"]
    R["species residual r^(k)_i"]
  end

  HK_OUT["node_features h^(k+1)"]

  HK_IN -->|"m_ij = DTP(h_j^(k), Y(r_hat); w_e)"| MIJ
  SHEDGE -->|"Y(r_hat)"| MIJ
  ELEN -->|"w_e = MLP_e(e_len)"| MIJ
  MIJ -->|"m_i = sum_j m_ij / N_bar"| MI
  MI -->|"z_i = Linear_contraction(m_i)"| ZI
  ZI -->|"epsilon_i = DTP(z_i, Y(v_hat); w_v)"| EPS
  SHVEL -->|"Y(v_hat)"| EPS
  UVEL -->|"w_v = MLP_v(u)"| EPS
  EPS -->|"a_i = Gate(Linear_update(epsilon_i))"| A
  HK_IN -->|"FCTP with species q"| R
  Q -->|"species one_hot"| R
  A -->|"h^(k+1) = (a_i + r_i) / sqrt(2)"| HK_OUT
  R --> HK_OUT
```

### Shape and irreps for the reference configuration

Reference configuration: `num_chem_elements=4`, `num_hidden_channels=64`,
`max_rotation_order=2`, `num_mp_layers=5`, `num_edge_rbf=8`, `num_vel_rbf=8`,
`edge_cutoff=5.0`, `num_edge_poly_cutoff=6`, `vel_max=0.2`, `avg_num_neighbors=10.0`,
with `o3_backend="e3nn"`. Probe shapes are for a single graph with `N=5` atoms and
`M=20` directed edges.

The `Notation` column gives the symbol used for each field in the formulas above;
superscript `(k)` is the message-passing layer index and `k=1,...,4` denotes the later
layers of the reference configuration.

| Stage / field | Notation | Irreps | Shape | Probe shape | Code |
|---|---|---|---|---|---|
| `pos` | $\mathbf{r}_i$ | — | `[N,3]` | `[5,3]` | graph input |
| `edge_index` | $(i,j)$ | — | `[2,M]` | `[2,20]` | [`atomic_graph.py:70-82`](../../../trajcast/data/atomic_graph.py#L70-L82) |
| `shifts` | $\mathbf{s}_{ij}$ | — | `[M,3]` | `[20,3]` | [`atomic_graph.py:70-82`](../../../trajcast/data/atomic_graph.py#L70-L82) |
| `edge_vectors` | $\mathbf{r}_{ij}$ | — | `[M,3]` | `[20,3]` | [`atomic_graph.py:149-155`](../../../trajcast/data/atomic_graph.py#L149-L155) |
| `edge_lengths` | $r_{ij}$ | — | `[M,1]` | `[20,1]` | [`atomic_graph.py:149-155`](../../../trajcast/data/atomic_graph.py#L149-L155) |
| `atom_type_embedding` | $\mathbf{q}_i$ | `4x0e` | `[N,4]` | `[5,4]` | [`_encoding.py:51-62`](../../../trajcast/nn/_encoding.py#L51-L62) |
| `edge_lengths_embedding` | $\mathbf{e}^{\mathrm{len}}_{ij}$ | `8x0e` | `[M,8]` | `[20,8]` | [`_encoding.py:97-106`](../../../trajcast/nn/_encoding.py#L97-L106) |
| `velocities_norm_embedding` | $\mathbf{u}_i$ | `8x0e` | `[N,8]` | `[5,8]` | [`_encoding.py:165-180`](../../../trajcast/nn/_encoding.py#L165-L180) |
| `sh_embedding_edge_vectors` | $\mathbf{Y}(\hat{\mathbf{r}}_{ij})$ | `1x0e+1x1o+1x2e` | `[M,9]` | `[20,9]` | [`_encoding.py:277-292`](../../../trajcast/nn/_encoding.py#L277-L292) |
| `sh_embedding_velocities` | $\mathbf{Y}(\hat{\mathbf{v}}_i)$ | `1x0e+1x1o+1x2e` | `[N,9]` | `[5,9]` | [`_encoding.py:277-292`](../../../trajcast/nn/_encoding.py#L277-L292) |
| raw `node_features` | $\mathbf{h}^{(0,\mathrm{raw})}_i$ | `12x0e+1x1o+1x2e` | `[N,20]` | `[5,20]` | [`models.py:179-186`](../../../trajcast/model/models.py#L179-L186) |
| `node_features` after `LinearInit` | $\mathbf{h}^{(0)}_i$ | `64x0e+64x1o+64x2e` | `[N,576]` | `[5,576]` | [`models.py:305-318`](../../../trajcast/model/models.py#L305-L318) |
| MP layer 0 edge weights | $\mathbf{w}^{(0,e)}_{ij}$ | — | `[M,960]` | `[20,960]` | [`_message_passing.py:394`](../../../trajcast/nn/_message_passing.py#L394) |
| MP layer 0 messages | $\mathbf{m}^{(0)}_{ij}$ | 15 paths x `64` | `[M,3264]` | `[20,3264]` | [`_message_passing.py:398-411`](../../../trajcast/nn/_message_passing.py#L398-L411) |
| MP layer 0 contracted messages | $\mathbf{z}^{(0)}_i$ | `64x0e+64x1o+64x1e+64x2o+64x2e` | `[N,1088]` | `[5,1088]` | [`_message_passing.py:292-303`](../../../trajcast/nn/_message_passing.py#L292-L303) |
| MP layer 0 velocity weights | $\mathbf{w}^{(0,v)}_i$ | — | `[N,1728]` | `[5,1728]` | [`_message_passing.py:424`](../../../trajcast/nn/_message_passing.py#L424) |
| MP layer 0 velocity TP output | $\boldsymbol{\epsilon}^{(0)}_i$ | 27 paths x `64` | `[N,5952]` | `[5,5952]` | [`_message_passing.py:424-428`](../../../trajcast/nn/_message_passing.py#L424-L428) |
| MP layers 1-4 edge weights | $\mathbf{w}^{(k,e)}_{ij}$, `k=1,...,4` | — | `[M,1920]` | `[20,1920]` | [`_message_passing.py:394`](../../../trajcast/nn/_message_passing.py#L394) |
| MP layers 1-4 messages | $\mathbf{m}^{(k)}_{ij}$, `k=1,...,4` | 30 paths x `64` | `[M,6528]` | `[20,6528]` | [`_message_passing.py:398-411`](../../../trajcast/nn/_message_passing.py#L398-L411) |
| MP layers 1-4 contracted messages | $\mathbf{z}^{(k)}_i$, `k=1,...,4` | `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e` | `[N,1152]` | `[5,1152]` | [`_message_passing.py:292-303`](../../../trajcast/nn/_message_passing.py#L292-L303) |
| MP layers 1-4 velocity weights | $\mathbf{w}^{(k,v)}_i$, `k=1,...,4` | — | `[N,1920]` | `[5,1920]` | [`_message_passing.py:424`](../../../trajcast/nn/_message_passing.py#L424) |
| MP layers 1-4 velocity TP output | $\boldsymbol{\epsilon}^{(k)}_i$, `k=1,...,4` | 30 paths x `64` | `[N,6528]` | `[5,6528]` | [`_message_passing.py:424-428`](../../../trajcast/nn/_message_passing.py#L424-L428) |
| `linear_updates` output (all layers) | $\tilde{\mathbf{y}}^{(k)}_i$ | `64x0o+320x0e+64x1o+64x1e+64x2o+64x2e` | `[N,1408]` | `[5,1408]` | [`_message_passing.py:363-367`](../../../trajcast/nn/_message_passing.py#L363-L367) |
| gated output / MP `node_features` | $\mathbf{a}^{(k)}_i$, $\mathbf{h}^{(k+1)}_i$ | `64x0o+64x0e+64x1o+64x1e+64x2o+64x2e` | `[N,1152]` | `[5,1152]` | [`_message_passing.py:431-444`](../../../trajcast/nn/_message_passing.py#L431-L444) |
| species residual FCTP output | $\mathbf{r}^{(k)}_i$ | same | `[N,1152]` | `[5,1152]` | [`_message_passing.py:434-437`](../../../trajcast/nn/_message_passing.py#L434-L437) |
| `LinearCompression` target | $\mathbf{c}_i$ | `16x1o` | `[N,48]` | `[5,48]` | [`models.py:360-369`](../../../trajcast/model/models.py#L360-L369) |
| `LinearReadOut` target | $\mathbf{y}^{\mathrm{pred}}_i$ | `2x1o` | `[N,6]` | `[5,6]` | [`models.py:371-377`](../../../trajcast/model/models.py#L371-L377) |
| conservation output `target` | $[\widehat{\Delta\mathbf{r}}^{\mathrm{corr}}_i,\ \mathbf{v}^{\mathrm{out}}_i]$ | `2x1o` | `[N,6]` | `[5,6]` | [`models.py:170-194`](../../../trajcast/model/models.py#L170-L194) |

</details>
