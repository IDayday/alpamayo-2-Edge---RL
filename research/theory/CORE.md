# Successful corrections under shared, limited observations

[Research overview](../README.md) · [Student and teacher training](../ALGORITHM.md) · [Numerical verification](CERTIFICATES.md) · [Reference choice](COMMITMENT.md)

## A question about supervision

A teacher sees the state and can choose among several high-return continuations. The autonomous student acts on a sensor history. Let scene $i$ have a nonempty finite menu $\mathcal B_i$ of qualified continuations $b=(\tau,\sigma)$. Each contains a takeover time and a complete schedule of experts. Changing either can change the entire history sequence. Let $A_{ib}\in\mathbb R^{m_{ib}\times d}$ be the weighted local response of the same student to a parameter change $w$, and $y_{ib}$ the desired weighted command changes. This includes the histories where the student's previous behavior should be preserved. Never separate steering, speed, or consecutive commands into independent menu choices. These matrices do not have to be equal across branches. There is no requirement for two raw observations to be exactly identical.

For one selection $S=(b_i)$, write
$$
 F(S)=\min_w\, w^\top B w+\sum_i\|A_{ib_i}w-y_{ib_i}\|_2^2,\qquad B\succ0.
$$
Here $B$ includes the weight prior and the response on retained successes. Partial observability enters through aliasing of rows in this response space. A small feature space, finite data or a strong parameter prior can induce this overlap even with a fully observed state. Therefore an observed overlap alone cannot identify partial observability as its cause.

## Sharp deterministic separation

Whiten each block by $T_i=A_{ib_i}B^{-1/2}$. Stack $T_i$ and $y_i$ vertically to form $T,y$. Let $K=TT^\top,\ D=\operatorname{blkdiag}(T_iT_i^\top)$. Assume uniformly for every allowed selection
$$
  (1-\rho)D\preceq K\preceq (1+(n-1)\rho)D,\qquad
  \max_{i,b}\|T_{ib}\|_{\mathrm{op}}^2\le R,
  \qquad 0\le \rho\le1.
$$
The endpoint $\rho=1$ always works by Cauchy–Schwarz. The lower bound is a condition about all blocks together. Pairwise cosine at most $\rho$ is generally insufficient for it.

**Theorem 1.** For even $n\ge2$, fixed finite $R>0$, the minimax multiplicative loss in $F$ of a deterministic selector restricted to scene-local labels equals
$$
  \Gamma=\frac{1+(1+(n-1)\rho)R}{1+(1-\rho)R}.
$$
A selector may know the scene index, $B$, the overlap bounds and every response matrix. Its decision for scene $i$ can use the labels in menu $i$ only. The comparator jointly chooses the menus and fits one student. Take instances with positive joint optimum, allowing dimensions to vary. The lower bound already holds with bounded scalar additive two-by-two labels, equal successful rewards and a branch-invariant linear student. The upper bound holds for any $n$, variable block sizes and branch-dependent observations. For $\rho=1$, an optimal worst-case local rule allocates exactly $B/n$ to each scene before independent minimization, as in our local control.

**Proof.** More generally assume $\alpha D\preceq K\preceq\beta D$ with $0\le\alpha\le1\le\beta$. Profiling by the normal equations gives $F(S)=y^\top(I+K)^{-1}y$. Define $C_s(S)=\sum_i y_i^\top (I+s T_iT_i^\top)^{-1}y_i$. Inversion reverses positive definite order, so $C_\beta\le F\le C_\alpha$. Diagonalizing $D$ gives $C_\alpha\le [(1+\beta R)/(1+\alpha R)]C_\beta$. Minimize $C_\beta$ separately and apply these bounds to the selected and optimal assignments. This proves the upper bound, including exact recovery when the joint optimum is zero. Completing the square separately gives the local prior $B/\beta$.

For the converse choose $B=I$, and a row in each scene
$$
  T_i=\sqrt R(\sqrt\rho\,e_0+\sqrt{1-\rho}\,e_i)^\top .
$$
The Gram matrix equals $R[(1-\rho)I+\rho\,{\bf 1}{\bf 1}^\top]$. Put $\alpha=1-\rho,\ \beta=1+(n-1)\rho$. The common mode costs $1/(1+\beta R)$ per unit squared norm and its orthogonal complement costs $1/(1+\alpha R)$. Present every scene with the same menu, ordered by time down the rows and schedule along columns,
$$
  \tfrac13\begin{pmatrix}1&-3\\3&-1\end{pmatrix}.
$$
Every deterministic local choice has a sign. Pick exactly half the scenes with the same sign by the pigeonhole principle. Keep their menus. In each other scene replace all four labels by the constant with opposite sign and magnitude $1/3$. The first half's choices cannot change. The two group means differ by at least $2/3$. Hence their between-group sum of squares is at least $n/9$, giving $F\ge n/[9(1+\alpha R)]$. A jointly chosen constant vector of the opposite sign and magnitude $1/3$ attains $n/[9(1+\beta R)]$. It is optimal since every entry has magnitude at least $1/3$ and this is the cheapest eigenmode. This matches the upper bound for every allowed $\rho$. The menus are additive in their two binary decisions. Repeated labels in the constant menus are allowed even when the privileged trajectories themselves differ. If all four labels must be distinct, approximate the constant menus by additive perturbations of vanishing size. The fixed half still cannot change and the optimal value is continuous over finite assignments. The same worst-case supremum follows. ∎

**Theorem 2.** On this same family, observing no improvement when optimizing either time or collaboration in isolation is consistent with the full factor $\Gamma$ improvement when optimizing both. This can happen even though the target is additive in the two decisions, with no reward variation or physical interaction between the axes.

**Proof.** Fix half the scenes to $-1/3$, the other half to the displayed menu. Use top left by default. In units of $1/3$ the starting vector has squared norm $n$ and mean zero. Changing just one axis in $k$ of the flexible scenes increases squared norm by $8k$. The squared norm in the common mode becomes at most $16k^2/n\le8k$, since $k\le n/2$. The contrast energy cannot decrease and common energy is nonnegative. Changing both axes gives the aligned vector $-{\bf1}/3$, attaining the joint optimum. The factor also follows from the eigencosts. ∎

These are worst-case results for deterministic selection. A randomized selector, one trained on other scenes' labels or a selector calibrated on this full label bank has a different information set. The result predicts the possibility of complementarity, not its sign on a particular driving benchmark. The lower-bound examples are abstract observation-limited tasks. They can be realized as one-command tasks where all menu commands satisfy the success gate and the student receives the indicated feature vector. The results give no unconditional bound on autonomous driving score.


## A certificate for a whole family of joint supervision choices

The spectral comparison above can be loose in a high-dimensional instance. Here is a test of a given discrete solution that retains the actual gradients and changing observation matrices. It supplies a tractable candidate proof, with no polynomial-time guarantee for arbitrary data.

Write $\ell_{ib}(w)=\|A_{ib}w-y_{ib}\|^2,\ H_{ib}=A_{ib}^\top A_{ib}, q_{ib}=A_{ib}^\top y_{ib}$. At the fitted point $w_S$ let $H=B+\sum_i H_{is_i}=LL^\top$ and define
$$
 \delta_{ib}=\ell_{ib}(w_S)-\ell_{is_i}(w_S),\quad
 z_{ib}=L^{-1}[(H_{ib}-H_{is_i})w_S-(q_{ib}-q_{is_i})],\quad
 D_{ib}=L^{-1}(H_{is_i}-H_{ib})L^{-\top}.
$$
All three vanish at $b=s_i$. Sums for the changes defining a competitor $T$ are written $(\delta,z,D)$. Direct completion of the square at $w_S$ in coordinates $L^\top(w-w_S)$ yields the exact exchange identity
$$
 F(T)-F(S)=\delta-z^\top(I-D)^{-1}z,\quad I-D\succ0 .
$$
In particular one can price one change, including full student refitting, without simulating another rollout. If any single change has negative $\delta$, or zero $\delta$ and nonzero $z$, there is an immediate strict improvement. For the remaining discussion assume neither occurs.

**Theorem 3 (simultaneous certificate).** Split the scenes into disjoint blocks. A block choice is any allowed joint choice within that block. Sum the above statistics within the block to obtain $(d,g,A)$. Define the symmetric matrix $Q=A+gg^\top/d$, with zero second term when $d=0$ and $g=0$. If symmetric matrices $C_j$ satisfy
$$
 C_j\succeq Q \text{ for every choice of block } j,\qquad \sum_j C_j\preceq I,
$$
then $S$ globally minimizes $F$. A block restricted to one fixed choice needs only that choice's $Q$, even when indefinite. If $m$ scenes may vary, adding $\varepsilon/m$ to each *changed* scene's $\delta$ before checking gives a certificate $F(S)-\min_T F(T)\le\varepsilon$. This allows negative local margins only if all augmented margins satisfy the same nonnegativity conditions.

**Proof.** For any competitor and any direction $v$, weighted Cauchy gives $(v^\top\sum_jg_j)^2\le(\sum_jd_j)\sum_{j:d_j>0}(v^\top g_j)^2/d_j$. Hence $D+zz^\top/\delta\preceq\sum_j C_j\preceq I$ when $\delta>0$. By the Schur complement this is equivalent to nonnegative profiled exchange cost. For $\delta=0$ all the $g_j$ vanish, giving zero cost directly. With augmented margins the competitor pays at most $\varepsilon$ more. This proves the gap bound. ∎

**Why grouping matters.** Merging two blocks with given choices replaces the sum of their two matrices by a smaller matrix. For positive margins the difference is exactly
$$
 \frac{d_1 d_2}{d_1+d_2}
 (g_1/d_1-g_2/d_2)(g_1/d_1-g_2/d_2)^\top .
$$
Grouping captures gradient cancellation or differences of response per unit local loss. For the single block containing every scene, testing all choices with $C=I$ is both necessary and sufficient. The missing information in a cheap separate certificate can thus be recovered selectively. Start with a zero majorant for each free scene, and for each alternative update $C\leftarrow C+(Q-C)_+$, where the positive part is spectral. Both old and new inequalities continue to hold. When the sum fails the test, branch on a scene selected using the leading eigenvector and unite fixed choices into one block. If certified leaves disjointly cover the product of all menus, the solution is certified. This is a post-hoc test of the recorded surrogate. A failed test is inconclusive. An unresolved full leaf can instead yield a better assignment from the exchange identity. Numerical checks use double precision, one-sided residual checks and explicit slack. They are not interval arithmetic proofs about the unrounded simulator.

**Selection algorithm.** Use several initial selections, alternate fitting $w$ and choosing minimizing branches at that $w$, then propose fusions and exact one-scene exchanges. The solver in choose.py independently verifies every accepted change. For a proposal with changed rows $Z_0$ in original coordinates, $U=H+\sum H_{ib}$ over proposed changes upper bounds every new precision. For a binary inclusion vector $x$, a majorant on change is $x^\top\delta-x^\top P x$ with $P=Z_0 U^{-1} Z_0^\top$. When $P_{ij}\ge0$, the pair is represented by a cut of weight $P_{ij}$ plus unaries $-P_{ij}$ at both vertices. When $P_{ij}<0$, use $2x_i x_j\le x_i+x_j$ for an upper bound tight at all-zero. This yields nonincreasing accepted moves. Normal equations, alternating minimization, dual prices, graph cuts and matrix-order inequalities are existing techniques. We isolate the sharp information separation, its implication for the two design axes and the grouped certificate as claims to compare with prior work. No claim of originality should rest solely on a tool used in their proofs.

**Separate lower bound.** For prices $p_i$ summing to zero, relax each scene to a separate copy of $w$ with prior $B/n$ and linear term $2p_i^\top w$. The lower bound is the sum over scenes of the minimum over the menu of $\|y_{ib}\|^2-(q_{ib}-p_i)^\top(H_{ib}+B/n)^{-1}(q_{ib}-p_i)$. Equality on coincident copies and independent minimization prove weak duality. The local rule corresponds to zero prices. Evaluate any improved prices using the exact finite minimum after smooth optimization.

## What transfers

On a bounded update set, suppose the weighted response vector for every allowed selection differs from a nonlinear supervised model by at most $\eta$ in Euclidean norm, uniformly at each update in that set. Including the same prior coordinates, the optimal residual norms for each fixed selection differ by at most $\eta$, by the triangle inequality and minimization. A selection within $\epsilon$ of the best squared linear cost therefore attains optimal nonlinear residual norm plus at most $2\eta+\sqrt\epsilon$ under those restrictions. A large approximation error makes the bound uninformative. The implemented tangent is on a final affine layer and the deployed training procedure changes five layers, with different robust losses, approximate denoising states and nonlinear optimization. Those discrepancies must be evaluated. A further dynamics stability or tracking-margin condition would be required to control an indicator of autonomous success. No such unconditional implication is assumed.


## When neither option helps in isolation and the losses themselves are additive

A critic can rightly observe that squaring even an additive scalar target creates within-scene interactions. The following exact result removes that explanation. It also separates the information cost of choosing locally from the option value of offering two decisions.

**Theorem 4 (pure coupling).** Suppose each scene's response operator and output dimension are invariant over its timing and schedule menu. Suppose the menus are rectangular. For each scene let 00 minimize its separate $C_\beta$ cost. For every corner 11 and its two one-axis alternatives 10 and 01, assume the target vectors satisfy $y_{00}+y_{11}=y_{10}+y_{01}$, and the two separate costs obey $C_\beta(10)+C_\beta(01)\le C_\beta(00)+C_\beta(11)$ in that scene. Here a corner may reuse either default coordinate. Assume fully optimizing either one of the two axes over the entire cohort while keeping the other at default does not improve $F$. Put $\Gamma=(1+\beta R)/(1+\alpha R)$. Then
$$
 \frac{F(00)}{\min_T F(T)}\le\frac{8\Gamma+1}{9}
$$
for positive optimum. The bound is attained for every $n\ge3$ with $\alpha=1-\rho,\ \beta=1+(n-1)\rho$. The construction has four distinct choices per scene. Even the squared loss at *every* fixed student in each scene has exactly zero two-way interaction. If each axis must make the objective strictly worse on every nonempty single-axis change, and all local optima must be unique, this remains the exact supremum for $\Gamma>1$.

**Proof of the bound.** Let $C=(I+\beta D)^{-1}$ and use coordinates $C^{1/2} y$. In these coordinates the profiled loss, divided by $\Gamma$, has quadratic form $P=C^{-1/2}(I+K)^{-1}C^{-1/2}/\Gamma$ with $I/\Gamma\preceq P\preceq I$. Write $u,v$ for the default and a global optimum, and $U=u^\top Pu,\ V=v^\top Pv$. The two crossed assignments are $m\pm z$, with $m=(u+v)/2$. Since squared Euclidean norms in these coordinates are separate costs, $\|u\|\le\|v\|$ and $4\|z\|^2\le\|u-v\|^2$. Each crossed assignment costs at least $U$, so
$$
 4U\le (u+v)^\top P(u+v)+\|u-v\|^2.
$$
Writing $L=I-P$, this is $2(U-V)\le\|u-v\|_L^2$. Let $h=\|v\|_L^2$ and $\Delta=U-V$. Then $\|u\|_L^2\le h-\Delta$ and $h\le(\Gamma-1)V$. Thus $2\Delta\le(\sqrt{h-\Delta}+\sqrt h)^2$. When $h=0$, $\Delta=0$. Otherwise solving on $0\le\Delta/h\le1$ gives $\Delta/h\le8/9$. This proves the result, including the zero-cost implication $V=0\Rightarrow U=0$.

**Construction.** Tensor the response in Theorem 1 with an identity on output space. Choose two collections of unit regular simplex vertices $e_i$ and $g_i$ in mutually orthogonal subspaces, each with zero sum and pairwise inner products $-1/(n-1)$. Let $c$ be an orthogonal unit vector. For each scene use
$$
 3y_{00}=-c+\sqrt8 e_i,\quad
 3y_{10}=c+\sqrt2(e_i+\sqrt3g_i),\quad
 3y_{01}=c+\sqrt2(e_i-\sqrt3g_i),\quad
 3y_{11}=3c .
$$
Each has unit norm, and vectors add across opposite corners. Expanding the squared loss at any fixed prediction proves within-scene additivity. Since $C$ is scalar times identity, all separate costs tie. For any single-axis choice changing $k$ of the $n$ scenes, the squared norm of the mean is
$$
  \frac{(2k-n)^2+8k(n-k)/(n-1)}{9n^2}\le\frac19.
$$
This follows by summing any $k$ vertices of a simplex and using $n\ge3$. With fixed total target norm, increasing the squared mean lowers cost when $\rho>0$. Neither axis alone can improve. The all-11 vector is constant across scenes and attains the minimum eigencost. At 00 one ninth of the squared norm lies in the common eigenspace, so the ratio equals $(8\Gamma+1)/9$. For strict inequalities append two extra orthogonal scalar components of amplitude $\epsilon$ marking time and schedule change respectively, extending the operator by the same tensor rule. The default is then uniquely cheapest locally. Every nonempty one-axis change has strictly positive extra cost, and the joint optimum varies continuously as $\epsilon$ tends to zero. A common rescaling keeps all norms bounded. ∎

**Scope.** In the real library, different choices usually change the subsequent histories, and the observed single-axis values are both positive. Thus Theorem 4 describes a possible source of interaction under controlled hypotheses. It is not a prediction that the measured gain equals the worst-case bound. Theorem 3 and the exact exchange identity allow different histories and address the measured optimization problem. In particular, a rank-deficient stacked student will often force $\alpha=0$. If the sum of individual block ranks exceeds the dimension of $w$, then $\operatorname{rank}K<\operatorname{rank}D$, so a strictly positive lower sandwich factor is impossible. Report empirical local-vs-joint loss and certified suboptimality separately from any worst-case factor.
