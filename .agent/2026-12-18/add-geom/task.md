# Add Geometry-Dynamics-couping aware self-supervised pretraining codes

Reference: 
paper: `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast/paper`
model architecture elaboration: `.agent/2026-12-20/understand-trajcast/report.md`

Notes:
1. raise me emails if you find any confusions and uncertainties from the following task description. For example, if the current model design (such as input output shapes) not allow the task requirements, you should NOT alter mode design by yourself but raise this issue to me.
2. based on the fact that your implementation MUST be the SAME as my instruction, it is also simple and concise.
3. you will be responsible for maintaining this repo. make small code change each time, track it by github, write concise and short documents. users who are totally unfamiliar with this repo must be able to understand it quickly and easily. 

Task: You are required to implement the following pretraining strategy and model architecture. Only do implementation but not any experiments.

Notations table (we adjust notations from `/mnt/shared-storage-gpfs2/lijiahang1/jobs/trajcast/.agent/2026-12-18/train-md17/emails/2026-12-20/check-timestep.md` to describe timesteps) 
| notation | meaning |
| -- | -- |
| Z, v, r | atomic types, velocity and 3d coordinate |
| i, j | node index |
| k, t | timestep or frame index, where t = 10*k. k is the real timestep from trajectories, t is use to indicate the subsampled index for train, valid and test. we mainly use t to denote subsampled timestep.   |
| 't | pseudo timestep | 
| $\tau$    | max pseudo timestep                  |

The current TrajCast:
$F(Z, v, r) = dr, dv$, where Z, v and r are atomic types, velocity and 3d coordinates, dr and dv are positional and velocity change to the next step, respectively. $F$ can be decomposed into $F_{backbone} \odot F_{head}$, where $F_{backbone}(Z, v, r) = h_i^t$, which is the final-layer atomic embedding. Also, we can extract final-layer edge message $m_{ij}^k$ from internal of $F_{backbone}$. $F_{backbone}$ is the architecture prior to the readout and momentum conservation, which are incorporated into $F_{head}$.

Pretraining TrajCast:
In pretraining, random velocities will be applied to atomic positions and atoms move along random velocities multiple "pseudo" steps. Then we obtain geometric features from each pseudo step, such as bond length and angles. The model is required to predict these geometric features across multiple pseudo steps given only the initial graph and velocity. Geometric features are seen as self-supervised pretraining signals built from dynamic graph structure. Learning on these geometric features enable model to learn the structure-dynamics-coupling information, helpful for MD trajectories prediction.

The original training setting estimate velocity of atom $i$ at the timestep $t$ ($t = 10k$) denoted by $v_i^t$ through $v_i^t = (r_i^{10k+1} - r_i^{10k-1}) / (0.5 * 2)_{fs}$. We define a pseudo velocity (Gaussian) distribution $N(v_i^t, \sigma_2)$, where $\sigma = ||v_i^t||_2 \times v_{scale}$, where $v_{scale}$ is a hyperparameter sweept by yourself. Let's denote pseudo velocity by $v_i^{'t}$ sampled from the pseudo velocity distribution. Be noted that $v_i^{'t}$ derives from $r_i^{10k+1} - r_i^{10k-1}$ rather than $r_i^{10(k+1)} - r_i^{10(k-1)}$. And the corresponding timestep is $1_{fs}$ rather than $10_{fs}$.

We then build a pseudo trajectory. Given the initial atomic position $r_i^t$ where $t = 10k$, we have $r_i^{'t} = r_i^{t}$ and $r_i^{'t+t_{pseudo}} = r_i^{'t} + t_{pseudo} *  v_i^{'t}$, where $t_{pseudo} = 0, 1, \cdots, \tau$. Based on the trajectory, We build these signals:

edge vector: For each pseudo step, we have $r_{ij}^{'t+t_{pseudo}} \in \R^3 = r_{j}^{'t+t_{pseudo}} - r_{i}^{'t+t_{pseudo}}$. Over multiple pseudo steps, we have $S_{ev}^t \in \R^{3 \times (\tau+1)} = [r_{ij}^{'t+t_{pseudo}},\ for\ t_{pseudo} \in 0, 1, \cdots \tau]$

edge length: For each pseudo step, we have $||r_{ij}^{'t+t_{pseudo}}|| \in \R^1$. Over multiple pseudo steps, we have $S_{el}^t \in \R^{\tau+1} = [||r_{ij}^{'t+t_{pseudo}}||\ for\ t_{pseudo} \in 0, 1, \cdots \tau]$

three-body angle: 
$$
\theta_{jik}^{'t+t_{pseudo}} \in \R^1
=
\cos^{-1}\left(
\frac{\mathbf r_{ij}^{'t+t_{pseudo}}\cdot \mathbf r_{ik}^{'t+t_{pseudo}}}
{\lVert\mathbf r_{ij}^{'t+t_{pseudo}}\rVert\,\lVert\mathbf r_{ik}^{'t+t_{pseudo}}\rVert}
\right).
$$
we have $S^t_{tba} \in \R^{\tau+1} = [\theta_{jik}^{'t+t_{pseudo}}\ for\ t_{pseudo} \in 0, 1, \cdots \tau]$

Given final-layer node embedding $F_{backbone}(Z^t, v^t, r^t) = h_i^t$ for all nodes $i$ and final-layer directional edge embedding $m_{ij}^k$ where $j$ and $i$ indicate neighbor and destination nodes, respectively, we define the following transformations
1. pseudo node embedding
$$h_i^{'t} = MLP_n(h_i^t)$$
2. pseudo edge directional embedding
$$h_{ij}^{'t} = MLP_e(m_{ij}^k) + h_i^{'t} + h_j^{'t}$$
3. edge vector
$$\hat S_{ev}^t = Linear(h_{ij}^{'t})$$
4. edge length (in practice, model training loss based on sqrt may be unstable. using square of $\hat S_{el}^t$ and $S_{el}^t$ to compute loss)
$$\hat S_{el}^t = ||\hat S_{ev}^t||_2$$
5. three-body angle
$$\hat S^t_{tba} = Linear(h_{ij}^{'t}+h_{ik}^{'t})$$

Notes:
* $MLP$ is only 2 linear layers with a nonlinearity inside the middle of MLP, just like classic Transformer architecture (attention is all you need). Using the gating nonlinearity. If there are multiple choices, set it to be a hyperparameter for tuning in the future.
* final-layer node and edge embedding may contains scalar, vector component (I am not sure). if yes, you should select correct component for computing pseudo signals. For example, edge vectors need vector components while length and angle should use scalar components.
* edge vector, length and angles are set to be hyperparameters. We may choose single one or combination of them.

