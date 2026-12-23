# When do unequal initial errors prevent common progress?

[Interpretation and data](../LEARNABILITY.md) · [Core theory](CORE.md) · [Positive gains](PARTICIPATION.md) · [Counterexample](../reference/margins.py)

## The problem and its scale

A local teacher choice changes both the directions the student should move and the loss level at which it starts. This section isolates the second effect. Use the same rank-two family as the centered game, and now give the less attractive initial label a cost $\delta_i\ge0$. Orient a unit vector $v_i$ toward the cheaper label. In whitened coordinates the two gains on case $i$ are
$$
 g_i^+(w)=2v_i^\top w-\|w\|^2,\qquad
 g_i^-(w)=-2v_i^\top w-\|w\|^2-\delta_i.
$$
The response ranges over all of $\mathbb R^2$. These gains are realizable with the observation matrix in the final example of the positive-gain note, with last target coordinates zero and $\sqrt{\delta_i}$. Every individual potential is one. Additional plans are permitted if the larger of these two gains dominates each one pointwise. A plan can be a different intervention time, a different sequence of collaborating experts or a change in both. Define $G_i=\max(g_i^+,g_i^-)$, and
$$
 N_n=\max_w\left(\prod_{i=1}^n [G_i(w)]_+\right)^{1/n},
 \qquad \overline N_n=\max_P\left(\prod_{i=1}^n [\mathbb E_P G_i(w)]_+\right)^{1/n}.
$$
Here $[z]_+=\max(z,0)$. The second maximization is over response laws of finite second moment. Truncation to the disk of radius two and compactness apply as in Theorem 24 since $G_i(0)=0$ and the centered envelope bounds $G_i$ from above. Positive pure value is equivalent to the existence of a single response and one fixed label per scenario giving all cases strict progress. We study worst case configurations, allowing repeated axes. A tolerance sufficient for all menus can be much smaller than what an observed bank tolerates.

## 1. An exact finite feasibility boundary

**Theorem 25.** For $n\ge3$, put
$$
 h=\frac{\pi}{n-1},\qquad d_n=4\cos(h/2)(1-\cos(h/2)).
$$
If every $\delta_i\le\delta< d_n$, then every bank admits a simultaneous positive response. At $\delta=d_n$ there is a bank with zero pure value and a strictly positive relaxed value. For every cap $\delta\ge d_n$ the supremum of $\overline N_n/N_n$ over banks with $N_n>0$ is infinite. In particular $d_n\sim\pi^2/(2n^2)$. The theorem does not constrain a problem with only one signed slope or arbitrary curvature.

**Common cap and angles.** It suffices for the lower guarantee to set every offset to the cap since increasing an offset only decreases the matched gain. Write $v_i^\top w=r\sin(x-\phi_i)$ on the full circle of circumference $2\pi$. At radius $r>0$, put
$$
 a=\arcsin(r/2),\quad b=\arcsin((r+\delta/r)/2),\quad
 L=a+b,\quad s=b-a.
$$
Use these symbols only when the arguments are at most one. Each case forbids two closed angular intervals, from $\phi_i-b$ to $\phi_i+a$ and from $\phi_i+\pi-a$ to $\phi_i+\pi+b$, modulo $2\pi$. They have length $L$. Call the first center rising and the second falling. The directed gap from the rising center $\phi_i-s/2$ to its partner equals $\pi+s$.

Choose $r=2\sin(h/4)$. At the critical cap, $a=h/4,\ b=3h/4$, by $\delta=2r\sin b-r^2$. For a smaller cap the arguments lie in range, $L<h,\ 0\le s<h/2,\ L-s=h/2$. If the intervals leave any direction out we are done. If the rising centers lie in an open semicircle, so do the $\phi_i$. Some direction then has all projections strictly positive, and a sufficiently small positive radius gives the conclusion.

**Covering forces a semicircle.** Suppose the intervals cover. The $2n$ centers in cyclic order, lifted as $c_{j+2n}=c_j+2\pi$, have gaps $\ell_j=c_{j+1}-c_j\le L$, with any ordering at ties. In particular $nL\ge\pi$, hence $s>0$. Each oriented partner distance $\pi+s$ uses either $n$ or $n+1$ gaps. Indeed $n-1$ gaps cannot span even $\pi$, and $n-2$ gaps cannot span the return distance $\pi-s$. A falling-to-rising distance uses $n-1$ or $n$ gaps. Subtracting $n$ from the permutation of partner indices thus gives a permutation of the cyclic indices moving each by at most one. It is a product of disjoint adjacent transpositions and fixed points. A cycle of length at least three on the cycle graph would be a full cyclic shift, impossible since only rising indices could move forward and only falling ones backward.

Write $\kappa=h-L>0$, so $s=h/2-\kappa$. The total unused length relative to the gap limit is
$$
 E=\sum_j(L-\ell_j)=2nL-2\pi=2h-2n\kappa.
$$
For an adjacent transposition at $j,j+1$ the first center is rising and the second falling. The partner involution forces the transposition at $j+n,j+n+1$ too. The two gaps sum to $2s$ since
$c_{j+n+1}=c_j+\pi+s$ and $c_{j+n}=c_{j+1}+\pi-s$.
Their contribution to $E$ is $2(L-s)=h$. There can be at most one such pair of transpositions. For consecutive fixed indices with different types, their gap and its opposite differ by $2s$, contributing at least $2s$ to $E$.

If there is no transposition, every type reverses after $n$ indices. There is exactly one type change per half turn in the index order, as $E<4s$ and there must be a change. Thus the $n$ rising entries are consecutive. The gap from the last rising to the first falling is at least $2s$ since its opposite equals that gap minus $2s$. The rising span is at most $\pi+s-2s<\pi$.

If there is a pair of transpositions, let their starts be $0,n$. The consecutive fixed indices $2,\ldots,n-1$ all have one type since $E<h+2s$. Move the origin by $n$ if needed to make that type rising. Then the rising indices are $0,2,\ldots,n$. We have $\ell_{n+1}=\ell_0+\ell_1$ by the position formulas above and $c_{n+2}=c_2+\pi+s$. Consequently
$$
 \pi-s=c_n-c_1=\sum_{j=1}^{n-1}\ell_j
 \le(n-1)L-\ell_0<\pi-\ell_0.
$$
It follows that $\ell_0<s$, so $c_n-c_0=\ell_0+\pi-s<\pi$. In both cases all rising centers lie in an open semicircle. This proves the lower guarantee including ties.

**Obstruction.** Place the rising zeros, before the common shift, at $\phi_j=jh,\ j=0,\ldots,n-1$, including both endpoints of a semicircle. Every feasible direction lies strictly between consecutive zeros on one of the two half circles. There is a positive projection to the left and a negative projection to the right, or the reverse on the other half. Write $u\in(0,h)$ for the distance to the zero on the positive side of this test, so feasibility requires
$$
 r<2\sin u,\qquad \delta<2r\sin(h-u)-r^2.
$$
In particular $0<r<2\sin h$. With $a=\arcsin(r/2)<u$ and $h\le\pi/2$,
$$
 \delta< 2r\sin(h-a)-r^2
 =4\cos(h/2)\,[\cos(2a-h/2)-\cos(h/2)]\le d_n .
$$
At $d_n$ positive participation is impossible. For $n\ge4$, a uniform direction at radius $2/\pi$ with sign matched to the projection gives each case expected gain $4/\pi^2-d_n/2>0$, since $d_n\le d_4<8/\pi^2$. This sign rule lower bounds the matched envelope, which can do better when the projection is small. For $n=3$, use the two equally likely responses $\pm v_0/2+v_1/4$, matching signs. The outer cases get $1-5/16-d_3/2>0$ and the middle one gets $1/2-5/16>0$. The maximum of the continuous product of positive parts on a fixed compact disk is continuous in the offsets by uniform continuity. Approaching $d_n$ from below proves the ratio assertion while preserving strict positivity. Taylor expansion gives $d_n=h^2/2+O(h^4)$ as $n\to\infty$.

## 2. A sharp asymptotic law below and at the limiting boundary

**Theorem 26.** For fixed $0\le\beta\le1/2$, require $0\le\delta_i\le\beta(\pi/n)^2$. Define
$$
 A=\frac{1+\sqrt{1-2\beta}}2 .
$$
As $n\to\infty$ the following two statements hold over all orientations and admissible offsets,
$$
 \inf N_n=(\pi A+o(1))/n,\qquad
 \sup\frac{\overline N_n}{N_n}=\left(\frac{4}{\pi^3 A}+o(1)\right)n .
$$
In either extremal problem, attaining the leading constant forces weak convergence of the empirical projective zeros to the uniform law. The same endpoint grid as in Theorem 25 with all offsets at the cap realizes both leading constants. For every fixed $\beta>1/2$ the ratio supremum over positive banks is infinite for all sufficiently large $n$, by Theorem 25. The asymptotics do not assert a rate uniform in $\beta$.

**An angular inequality.** Pass to an arbitrary subsequence on which the projective zero measures $\mu_n$ converge weakly to $\mu$ and $nN_n/\pi\to S\in[0,\infty]$. Write $\lambda$ for normalized projective length, $\rho=d\mu_{\rm ac}/d\lambda$ and $U=\log(2|\sin|)*\mu,\ H=(\pi/2)|\sin|*\mu$ as in Theorem 24. If $S=\infty$, the lower bound is automatic and the normalized ratio vanishes since each gain is at most one. For finite $S$, the centered upper bound on each gain gives
$$
 \limsup\overline N_n\le(4/\pi^2)\|H\|_\infty^2 .
$$
For any fixed $\alpha>0$, set $r=\pi\alpha/n$ and pad every offset to the cap for a sufficient feasibility test. The two angular exclusions per case have length $L$ as above, with $nL/\pi\to F(\alpha)=\alpha+\beta/(2\alpha)$. On the full circle outside those exclusions the padded gains are positive and their log geometric mean after division by $r$ is at most $\log(N_n/r)$. The sum of the corresponding log kernels divided by $n$, with each log set to zero on its forbidden arcs, tends in measure to the projective potential $U$ lifted to the full circle. Indeed the positive and negative half sines involve subtractions $r$ and $r+\beta(\pi/n)^2/r$, respectively. Both tend to zero and the $L^1$ error of each translate tends to zero uniformly in orientation by the logarithmic translation argument in Theorem 24. Convolving the centered kernel with $\mu_n$ gives $L^1$ convergence by continuous approximation.

Consequently up to a set of vanishing length the exclusions cover $\{e^U>S/\alpha\}$, first testing strictly above that level by fixed slack. For any nonnegative continuous projective test function the integral on the union is bounded by its sum on the arcs. Their two centers per case project within $O(1/n)$ of the same zero, with the constant depending on $\alpha,\beta$. Using uniform continuity and the weak limit gives
$$
 \mathbf 1_{\{e^U>S/\alpha\}}\lambda\ \le\ F(\alpha)\mu .
$$
For any fixed $T\ge S,\ T>0$, it follows by taking densities simultaneously at positive rational $\alpha$ and optimizing over $\alpha>T e^{-U}$ that
$$
 \rho\ \ge\ h_T(U),\qquad
 h_T(u)=\frac1{F(\max\{\sqrt{\beta/2},T e^{-u}\})}\quad\lambda\text{-a.e.}
$$
The scalar function is nondecreasing, $F(A)=1$, and $A\ge\sqrt{\beta/2}$. In particular $h_T(u)\ge1$ for $u\ge t=\log(T/A)$, strictly above one for $u>t$ if $\beta<1/2$.

**An upper barrier for the log potential.** Let $D$ be the projective Fourier operator with multiplier $|k|$ on $e^{2ikx}$. Let $P_z$ be the Poisson convolution with multiplier $z^{|k|}$ for $0<z<1$, a positive probability kernel. Then $U_z=P_z U$ is smooth, and
$$
 2D U_z=1-P_z\mu\le1-P_z h_T(U)
$$
by the Fourier coefficients in Theorem 24. For any real smooth $f$ and $p=(f-t)_+$,
$$
 \int p\,Df\,d\lambda\ge\operatorname{Var}_\lambda(p).
$$
Indeed in the double integral for $\langle p,(I-P_y)f\rangle$, symmetrize using the even kernel. The product of differences is at least the squared difference of $p$ since truncation is monotone and 1-Lipschitz. After division by $1-y$, the right side is at least the variance by Parseval and $(1-y^{|k|})/(1-y)\ge1$ for $k\ne0$. For the left side let $y\uparrow1$ using square summability of $|k|\widehat f(k)$. Apply this to $U_z$. The functions $U_z$ are bounded above by $\log2$, $U_z\to U$ in $L^2$ by the square summability of the log coefficients and $|\widehat\mu(k)|\le1$. The function $h_T(U)$ is bounded for fixed $T>0$ since $U\le\log2$. Poisson approximation in $L^2$, followed by Cauchy-Schwarz, gives
$$
 2\operatorname{Var}_\lambda((U-t)_+)
 \le\int (U-t)_+(1-h_T(U))\,d\lambda\le0 .
$$
Thus $U\le t$ almost everywhere, or $U$ is constant and larger than $t$. The mean is zero, and a constant forces $\mu=\lambda$ by Fourier uniqueness. For $\beta<1/2$ the second possibility is excluded by the strict inequality above. For $\beta=1/2$ it requires $T<A=1/2$ and $\mu=\lambda$.

**The critical case.** Here we show $S\ge1/2$ if $\beta=1/2$ and $\mu=\lambda$. A first-order count alone is inconclusive at this point. Keep the padding and use $r=\pi/(2n)$. For the exclusions from Theorem 25,
$$
 L=\pi/n+O(n^{-3}),\qquad s=\pi/(2n)+O(n^{-3}).
$$
Let $E_n$ denote the open complement of their union on the full circle, with normalized length $e_n$. First $e_n\ge c_0/n$ for some absolute $c_0>0$ and all sufficiently large $n$. In fact $\sum_j(\ell_j-L)_+=2\pi e_n$. Hence $\sum_j|\ell_j-\pi/n|\le4\pi e_n+O(n^{-2})$, using the zero total deviation from $\pi/n$. The sum of gaps from one center to its partner is $\pi+s$, at distance at least $\pi/(3n)$ from every integer multiple of $\pi/n$ for large enough $n$. This proves the bound.

Let $X$ be uniform on $E_n$ and $J$ a uniform case independent of $X$. Let $Z$ be the geodesic distance from $X$ to the two closed exclusions for case $J$. For $0<u<1$ we have, with an absolute constant $C$,
$$
 \Pr\{Z\le u\}\le C\min\{u/e_n,\ u+e_n+1/n\}.
$$
Conditional on $J$, the interval ends have neighborhoods of total outside length at most $4u$. For the other bound condition on $X$. All intervals at distance at most $u$ lie in the arc of radius $u+L$ about $X$. Their length with multiplicity is bounded by that arc length plus the total excess multiplicity $2nL-2\pi(1-e_n)=O(e_n+1/n^2)$. Divide by $nL$ to bound the fraction of cases. Therefore for $0<q<1$,
$$
 \mathbb E\!\left[\max\{0,\log(q/Z)\}\right]=\int_0^q\Pr\{Z<u\}\,\frac{du}u=o_{q\downarrow0}(1)
$$
in the sense of a limit superior in $n$ followed by $q\downarrow0$. To see this, if $e_n\ge\sqrt q$ use the first bound alone, giving $C\sqrt q$. Otherwise split at $e_n^2$ and use the second bound above that point. Equivalently, pass along a subsequence on which $e_n$ converges. A positive limit gives a bound proportional to $q$. For limit zero split at $e_n^2$, use $1/n=O(e_n)$ and bound by $C'(q+e_n+e_n|\log e_n|)$. The equality follows by Tonelli for nonnegative functions.

On $E_n$, the padded matched gain divided by $r$ is $2\sin y-2\sin z$ for distance $y\le\pi/2$ to a nearest zero and $z=a$ or $b$ according to the sign. On each allowed half wave the two adjacent forbidden endpoints have the same inward extent $z$, so $Z=y-z$. This quantity gives a uniform lower bound $2\sin y-2\sin z\ge c_1 Z$ with $c_1>0$ by the secant bound for sine as $z=O(1/n)$. Compare its log to $\log\max(2\sin y,\epsilon)$, with fixed small $\epsilon>0$. On $2\sin y\ge\epsilon$ the error is $O(1/(n\epsilon))$, and otherwise the loss is bounded by $[\log(\epsilon/(c_1 Z))]_+$. For each fixed $\epsilon$, the case average of the truncated kernel tends uniformly in $X$ to its uniform-circle integral by weak convergence and compactness of translates. This integral tends to zero by domination by $|\log(2|\sin|)|+\log2$ for $\epsilon<1$. The preceding estimate therefore bounds the lower limit of the expected log gain divided in argument by $r$ by zero from below. A maximum over $E_n$ in the sense of supremum dominates its average. Thus $\liminf N_n/r\ge1$, which proves the assertion.

**Finishing the upper bound.** The barrier at any $0<T<A$ with $T\ge S$ is impossible by zero mean and the critical-case argument. Thus $S\ge A$. Set $T=S$. Now $U\le\log(S/A)$ almost everywhere and $z=S e^{-U}\ge A$, so
$$
 \rho\ge1/F(z)\ge A/z=(A/S)e^U .
$$
The middle inequality follows since $F(z)/z$ is nonincreasing and $F(A)=1$. Put $c=A/S$. This is exactly the density hypothesis in Theorem 24. Its positive remainder measure $\mu-c(1+U)\lambda$ gives $\|H\|_\infty^2\le1/c$, strictly if $c<1$, and equality at $c=1$ forces $\mu=\lambda$. Consequently $\limsup\overline N_n/(nN_n)\le 4/(\pi^3 A)$. If $S=A$, the barrier and zero mean already imply uniformity. Compactness of probability measures on the projective circle and the extended scalar interval permits these subsequence arguments for every triangular array. This yields the uniform extremal estimates at fixed $\beta$ and the necessary weak limit in either equality case.

**Attaining both constants.** In the endpoint grid of Theorem 25, a positive response has $r\le2h$ and
$$
 \delta<2r\sin(h-a)-r^2\le2rh-2r^2
$$
since $a\ge r/2$. Hence $r<(h+\sqrt{h^2-2\delta})/2$ for $\delta=\beta(\pi/n)^2$. The first $n-1$ zeros are equally spaced projectively. The product of $2|\sin(x-\phi_i)|$ is at most four by roots of unity and one extra factor. Ignoring subtractions yields $N_n\le4^{1/n}(h+\sqrt{h^2-2\delta})/2$. In the other direction the sign rule at radius $2/\pi$ with uniform direction gives $\overline N_n\ge4/\pi^2-\delta/2$. Together these attain the two limits.

## Interpretation for closed-loop teaching

A cost difference of order $n^{-2}$ can change whether common progress is possible even with identity quadratic coefficient, unit slope vectors $q_{i,\pm}=\pm v_i$ (gradients $2q_{i,\pm}$ at zero), two labels and a two-dimensional response. A conditional label choice can promise substantial improvement even at the obstruction. The conclusion gives a reason to measure initial costs and pre-commit to feasible labels before comparing students. The theorem is about a uniform guarantee in a specific model. It does not give a necessary tolerance for a measured dataset. In particular, forcing the numerical threshold on heterogeneous NavSafe trajectories, or assigning a new label after observing each student's response in an autonomous comparison, would be unjustified. Actual uncentered gain margins can be checked directly with the observed matrices.
