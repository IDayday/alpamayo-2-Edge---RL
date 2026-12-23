# Choosing references before or after seeing the student

[Interpretation and data](../LEARNABILITY.md) · [Core theory](CORE.md) · [Positive gains](PARTICIPATION.md)

**Question.** A successful intervention at time $\tau$ using schedule $e$ is a whole future, not just the next action. A student has to respond to the sensory histories on that future. Suppose we inspect several fitted students and, separately on each scenario, match each response to whichever successful future is most favorable. How seriously can that overstate the ability to learn one assigned set of futures?

## 1. Two orders of the quantifiers

For integers $n,K\ge1$, each of $n$ scenarios has a finite nonempty menu $M_i$ of verified successful repairs. The local coordinates $w$ represent one change to the shared sensor policy. Let $g_{ib}(w)$ be an improvement over that same student's parent, measured on the fixed observation and command pairs of branch $b=(\tau,e)$. Positive means progress. A natural local model has
$$
g_{ib}(w)=2q_{ib}^{\top}w-w^\top H_{ib}w,\qquad H_{ib}\succ 0 .
$$
Retention constraints may enter $H$, for example as a common regularizer. These coordinates describe a training proxy. Only the native student drives at test time.

For a class of admissible responses and a distribution $P$ supported on at most $K$ of them, compare
$$
C = \sup_{(b_i),P}\min_i\mathbb E_{P} g_{ib_i}(w),\qquad
A_K=\sup_P\min_i\mathbb E_{P}\max_{b\in M_i}g_{ib}(w).
$$
The assignment in $C$ must be common to the different realized responses. To define $A_K$, the reference for each realization can change. This is an optimistic diagnostic when claiming that a fixed assignment is learnable. It is legitimate if the intended quantity really is distance to the set of successful responses. Equivalently, allowing arbitrary *correlation* between reference and response can achieve the second criterion. The inequality is not a claim of chronological causation. An actual teacher who chooses the branch before training might still induce such correlations by randomizing assignments jointly with training. We never equate fitting a reference with having learned *from* it.

If the response class is nonempty and convex and every branch gain is real and concave, Jensen applied to each fixed branch gives one inequality. Dirac laws and optimal labels at any given response give the reverse. Thus
$$
 C=A_1=\sup_w\min_i\max_{b\in M_i}g_{ib}(w).
$$
For the quadratic gains above on an unrestricted finite-dimensional Euclidean space this supremum is attained. Each positive-definite cost dominates the linear part at infinity and the menus are finite. Hence the continuous objective tends to $-\infty$ as $\|w\|\to\infty$. For any one assignment $S$, its best attainable worst gain also equals
$$
 C(S)=\min_{p\in\Delta_n}Q_p^\top H_p^{-1}Q_p,\quad
 Q_p=\sum_i p_i q_{iS_i},\quad H_p=\sum_i p_iH_{iS_i}.
$$
Here the response space is unrestricted. The formula follows by strong duality for the hypograph program with the common gain as a free variable, strict feasibility by taking it negative at zero, and completion of the square. An arbitrary $w$ and simplex weight vector certify a lower and upper bound for that assignment. For $H=I$ this is the squared distance to the convex hull of the selected responses. Fixed-task common descent, margin clustering and max-min label selection are established parts of the literature. See [Liu et al.](https://arxiv.org/abs/2110.14048), [Karnin et al.](https://arxiv.org/abs/1107.1358), and [Cabannes et al.](https://proceedings.mlr.press/v119/cabannnes20a.html).

## 2. A sharp bound with a finite number of realized responses

Here and throughout the signed examples use the entire Euclidean space, in particular the unrestricted plane $w\in\mathbb R^2$ in Theorem 23. In common whitened coordinates $H=I_2$, the convex hull of corrections in menu $i$ is exactly $[-v_i,v_i]$ where $v_i$ is a unit vector. It suffices to include its two endpoints. Let $t_0=\pi/(2n)$ and $s=\pi/(2K)$. For $n\ge2$ the following bounds hold.

**Theorem 23.**
$$
\sqrt{A_K/C}\ \le\
\begin{cases}
\displaystyle\frac{1+\cot(s)\cot(t_0)}{K}, & 2K\le n,\\[4pt]
\displaystyle\frac{1}{n\sin^2(t_0)}, & 2K>n .
\end{cases}
$$
The first inequality is sharp whenever $K$ divides $n$. The unrestricted second bound is sharp for every $n$. On the equally spaced extremal construction the smallest support attaining the unrestricted bound is $n/2$ for even $n$, and $n$ for odd $n$. No sharpness claim is made for the other finite pairs. In particular, with $A_\infty=\sup_{K\ge1} A_K$, the largest possible unrestricted ratio $A_\infty/C$ in this family is asymptotic to $16n^2/\pi^4$. Even two responses suffice for a quadratic increase along even $n$.

**Proof.** Write $m_K=\sqrt{A_K}$. A response of length $r_j$, with unit direction $u_j$ and probability $\pi_j$, contributes $2r_j|v_i^\top u_j|-r_j^2$. For $R=\sum_j\pi_j r_j>0$, let $p_j=\pi_j r_j/R$. The quadratic contribution is at least $R^2$. Set $m=\min_i\sum_j p_j |v_i^\top u_j|$. Optimizing $2Rm-R^2$ yields $m^2$ at $R=m$, achievable with constant lengths and probabilities $p$. The zero case gives no larger value. Thus
$$
 m_K=\max_{p,u}\min_i\sum_{j=1}^K p_j |v_i^\top u_j|,\qquad p\in\Delta_K,\quad u_j\in S^1 .
$$
Order the axes $v_i$ modulo $\pi$, with consecutive gaps $g_i$, including the wrap. Set $2t=\max_i g_i$. For one direction the nearest zero of the absolute cosine determines the worst response. The center of a largest gap among the zeros gives $m_1=\sin t$ and $t\ge t_0$.

**Bound with no support restriction.** If $2t\ge\pi/2$, all axes can be oriented in an arc of length $d=\pi-2t\le\pi/2$. For any unit direction the average absolute projection on the two extremes is at most $\max(\cos(d/2),\sin(d/2))=\sin t$. Thus there is no gap. This covers coincident axes as well.

Otherwise construct the polygon tangent to the unit disk with opposite pairs of edges parallel to the $v_i$ and their negatives. Each edge for direction $i$ has length $z_{i-1}+z_i$, with $z_i=\tan(g_i/2)$. Merge repeated directions, allowing zero gaps in the formula. The circumradius about zero is $\sec t$. Following the edges in order shows that this centered polygon is the Minkowski sum of the segments with half those edge lengths in the given directions. Consequently, with weights $a_i=(z_{i-1}+z_i)/(2\sum_j z_j)$,
$$
 \sum_i a_i |v_i^\top u|\le \frac{1}{\cos t\sum_j z_j}
 \le\frac{1}{n\cos t\tan t_0}
$$
for all unit $u$, by the support function of the polygon and convexity of tangent. Taking the average over directions with weights $p_j$, then bounding the minimum over scenarios by the weighted average, gives $m_K/m_1\le 1/(n\tan t_0\cos t\sin t)\le 1/(n\sin^2 t_0)$. The last inequality uses $t_0\le t<\pi/4$. The bound is at least one for $n\ge2$.

**Additional restriction to $K$ directions.** We need only $2\le K\le n/2$. The case $K=1$ is an identity. If $s/2\le t<\pi/4$, the preceding polygon bound gives $m_K/m_1\le 2/(n\tan t_0\sin s)$. This is at most $\cos(s-t_0)/(K\sin s\sin t_0)$ since
$$
 2t_0/s\le\cos s+\sin s\tan t_0.
$$
Indeed the right side minus the left side decreases for $0\le t_0\le s/2$, as $s\le\pi/4$, and is zero at the upper endpoint.

Take $t\le s/2$. The sum of segments $\sum_j[-p_ju_j,p_ju_j]$ is a symmetric polygon of perimeter 4 with at most $2K$ vertices. A single segment has perimeter twice its length. Scale by $1/m_K$ at optimality. Its support in each required direction and its negative is at least one. Retain an inclusion-minimal centrally symmetric subset of the vertices covering all those directions by projections of at least one. Its convex hull has perimeter at most $4/m_K$, by monotonicity of planar convex perimeter or by shortcutting edges.

Let there be $k\le K$ antipodal pairs of retained vertices. Each has radius $r_j=\sec d_j\ge1$, covering the arc of angular radius $d_j\in[0,\pi/2)$ about its radial direction. Work cyclically over a half turn. Consecutive radial directions have gaps $2x_j$ summing to $\pi$. Then $2x_j\le d_j+d_{j+1}+2t$. To see this, lift the arcs periodically to the real line. An arc with center outside an adjacent pair that extends inside their uncovered interval from the left or right would contain the entire nearer arc, violating minimality. The uncovered interval can therefore have length at most the largest gap between required directions. All chosen vertices are extreme points of the original polygon. The distance between successive vertices is at least $(r_j+r_{j+1})\sin x_j$, by projecting onto the perpendicular to the bisecting radius. Convexity of secant and the gap bound imply
$$
 \frac1{m_K}\ge\sum_{j=1}^k F(x_j),\qquad
 F(x)=\frac{\sin x}{\cos((x-t)_+)}.
$$
On $[t,\pi/2]$ this function is $\sin t+\cos t\tan(x-t)$, hence convex. Its tangent line at $s$ lies below zero at the origin, because $sF'(s)-F(s)\ge0$ already at $s=2t$ by $2t\ge\sin(2t)$, and this difference is nondecreasing in $s$. On $[0,t]$ the function is the concave sine, so that same line is below it at both endpoints and throughout. Summing the line at the $x_j$ and using $k\le K$, $\sum x_j=Ks$, gives $\sum F(x_j)\ge KF(s)$. Division by $\sin t$ gives the desired $(1+\cot(s)\cot(t))/K$, largest at $t=t_0$. The same bound exceeds or equals one by $t_0\le s/2$, so also covers $2t\ge\pi/2$.

**Attainment.** Take equally spaced projective axes with angles $2it_0$. For $K\mid n$, choose equally weighted directions at angles $\pi/2+t_0+2js$. The sum of absolute sines divided by $K$, for a phase $x$ in $[0,2s]$, is $\cos(x-s)/(K\sin s)$ by summing a geometric series. The closest grid phases to the endpoints are at distance $t_0$. The minimum is $\cos(s-t_0)/(K\sin s)$, as claimed. Taking $K=n$ attains $m_\infty=1/(n\sin t_0)$.

For equality the average over all $n$ constraints must be maximal for each supported direction. The same half-turn sum shows that the directions must belong to the grid $\pi/2+(2j+1)t_0$, and all $n$ expected projections must equal $1/(n\sin t_0)$. Write the grid weights as $p_j$ and projections $h_i$. The neighboring second difference
$$
 h_{i-1}+h_{i+1}-2\cos(2t_0)h_i
 =2\sin(t_0)(p_{i-1}+p_i)
$$
follows by applying the sinusoidal recurrence except at the two nearest absolute-value cusps. Hence $p_{i-1}+p_i=2/n$. For odd $n$ the only solution is uniform. For even $n$ the solutions alternate, and putting all mass on alternate slots attains the bound with $n/2$ directions. This completes the proof.

**Why the two switches can matter.** For the regular family $n\ge3$, reverse the sign of axis 1 among axes numbered from zero. The first three resulting vectors have zero convex combination with coefficients proportional to $1,2\cos(2t_0),1$. Include the four plans
$$
\begin{pmatrix} v_i&-\epsilon v_i\\ \epsilon v_i&-v_i \end{pmatrix},\qquad 0\le\epsilon<1 ,
$$
where rows choose intervention times and columns choose a single expert or a cooperative schedule. The mixed difference of the displayed correction vectors is zero. All four branches can have identical teacher success. One can realize the gains as reductions of squared errors with $H=I$ by using an identity observation operator and targets at the indicated vectors, padding with a zero derivative row to equalize the original error. Granting only one axis from the upper-left plan leaves a scenario with nonpositive projection of its $v_i$ for every direction. For a unit direction $u$ with $v_i^\top u\le0$, either restricted menu in that case gives gain at most $2r\epsilon-r^2$ at $w=ru$. Hence the committed value $C$ is at most $\epsilon^2$ with either restriction. This bound concerns $C$ alone. Granting both axes gives $C=\sin^2 t_0$ and exactly the preceding finite-support contrast, even with arbitrarily small positive $\epsilon$ and four distinct targets.

## 3. Scope, checks and a second implication

In arbitrary dimension the signed problem with one response is the furthest-hyperplane problem. In dimension one use a unit response, which gives $C=1$ by choosing the matching signs. In dimensions at least two the [Jiang–Polyanskii zone theorem](https://arxiv.org/abs/1703.10550) immediately gives $C\ge\sin^2(\pi/(2n))$ on the unit signed family. Otherwise zones centered on the zero great spheres of the absolute projections, of total width strictly less than $\pi$, would cover the sphere. The planar example attains this lower bound. In particular any $b$-scenario subset of that example gives a value at least $\sin^2(\pi/(2b))$. Even in rank two there is no bound independent of $n$ on the size of a subset that certifies a constant-factor upper estimate of the positive worst gain when menus may change. This allows deletion only, without synthetic constraints or rescaling. In contrast, for *fixed* branches the closest point of the selected convex hull is certified by at most three points in dimension two.

The zone bound, fixed-choice duality, and general phenomenon of a gap between pure and mixed strategies are prior tools. See also the neighboring topic of [polarization on the circle](https://arxiv.org/abs/1208.5261), which treats unweighted freely positioned points and a different kernel class. The proposed result to assess for priority is the finite-response *ratio*, its extremizing schedule construction and support parity for discrete tasks. No claim of literature priority follows from the search alone.

Perturbing every branch's gain uniformly by at most $\delta$ on a common bounded feasible set changes each value by at most $\delta$, by monotonicity of maximum, minimum and expectation. Thus absolute gaps are meaningful under bounded proxy error. A multiplicative guarantee requires additional control near zero. In particular, no height, isotropy or symmetry calibration in NavSafe justifies applying the planar ratio numerically there. The comparison on learned responses uses fixed empirical distributions. Its matched-minus-committed gap is directly measurable without fitting the idealized game. The native autonomous scores are never evaluated by selecting a reference.

For a numerical comparison using recorded responses, see the [fixed-history data](../results/fixed_references.csv) and [reference calculation](../reference/learning.py). The six fitted policies are fixed in that analysis. The theoretical supremum also optimizes the law of responses.
