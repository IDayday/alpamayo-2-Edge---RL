# Can every case benefit from one response?

[Interpretation and data](../LEARNABILITY.md) · [Core theory](CORE.md) · [Fixed assignments](COMMITMENT.md) · [Unequal initial costs](OFFSETS.md)

This addresses a limitation of fitting the sum of command errors. A small residual summed over different teacher histories can hide a complete absence of progress on some of them. The problem is particularly acute when the teacher could have replaced a hard-to-teach branch with a different feasible one. The analysis conditions on the closed-loop records in the bank. It is a decision problem about those records. It does not identify the set of all physical recoveries or imply monotone improvement after a nonlinear optimizer is deployed.

## 1. Utilities, one coherent future and a common student

Assume $n\ge1$ nonempty finite menus, finite-dimensional unrestricted responses, and finite real matrices. Let $b$ denote a verified pair of entry time and whole collaboration schedule. Changing it can change all post-entry states. Take $H_{ib}=A_{ib}^\top A_{ib}$, $q_{ib}=A_{ib}^\top y_{ib}$, $D_{ib}=\|y_{ib}\|^2$, with weights absorbed into rows. The same response $w$ must operate on all observed histories, using only their sensor-derived features. Let $B\succ0$ register prior curvature and the cost of disturbing known successes. The design allocates $B/n$ to each repair. Define
$$
 U_{ib}=H_{ib}+B/n,\qquad d_i=\min_b D_{ib},\qquad
 g_{ib}(w)=d_i-D_{ib}+2q_{ib}^{\top}w-w^\top U_{ib}w .
$$
This defines a conservative disagreement point. Selecting a demonstration that originally required a large correction does not by itself create utility. The resulting residual and the case's charge for disturbing earlier behavior must beat the *smallest* initial cost in that same menu. This is more demanding than improvement relative to the assigned branch alone. It does not assert that an arbitrary deployment requires simultaneous gains.

Each case has individual potential $r_i=\max_b(d_i-D_{ib}+q_{ib}^{\top}U_{ib}^{-1}q_{ib})$. Zero potential rules out strict participation in this model. For $r_i>0$ and $g_{iS_i}(w)>0$ maximize
$$
 L(S,w)=\sum_i\log(g_{iS_i}(w)/r_i),\qquad
 N=\exp\big(\max_{S,w} L(S,w)/n\big).
$$
Use $N=0$ if the positive domain is empty. The denominator cancels in optimization. Each selected case must actually gain before a large benefit on another case can matter. This is a secondary way to generate a training assignment. The main joint selector in the autonomous benchmark minimizes summed cost. A subsequent neural training step on the selected data is an approximation to these local models.

Bargaining for multiple objectives already has precedents, including [Navon et al.](https://arxiv.org/abs/2202.01017). Here each alternative determines the data and the optimization is over whole interventions and a shared response. Neither using a logarithm nor maximizing a worst-case margin is claimed as new.

## 2. Feasibility, numerical methods and checks

End the normalized analysis if any $r_i=0$, which gives $N=0$. Assume all $r_i>0$ below. For assignment $S$, let $F_i=g_{iS_i}/r_i=c_i+2a_i^\top w-w^\top V_i w$. Then
$$
 \gamma(S)=\max_w\min_i F_i(w)
 =\min_{p\in\Delta}\left[\sum_i p_i c_i+
 \left(\sum_i p_i a_i\right)^\top\left(\sum_i p_iV_i\right)^{-1}\left(\sum_i p_i a_i\right)\right].
$$
Strong duality follows as in the commitment lemma. Here take the common slack variable strictly below $\min_i c_i$ at zero and note that every convex combination of the $V_i$ is positive definite. A positive primal point establishes feasibility. A single strictly negative simplex witness rules out even weak simultaneous gain with those assignments and this retention charge. A weighted sum can give this negative certificate even though every assignment is individually feasible case by case.

For a strictly feasible assignment, $L$ is strictly concave on its bounded convex positive domain (each constraint is strictly concave quadratic with negative definite curvature) and tends to $-\infty$ at the boundary. The maximizer is unique in $w$. With $z_i=1/g_i(w)$, $v_i=q_i-U_iw$, $b=\sum z_iv_i$, $M=\sum z_iU_i$, its gradient is $2b$ and negative Hessian is $2M+4\sum z_i^2v_iv_i^\top$. Its fixed-choice suboptimality is at most $b^\top M^{-1}b$, by the tangent inequality for log at the current positive gains, maximizing the resulting quadratic. For a single replacement $i:j\to k$ the upper bound on log improvement becomes
$$
 z_i(g_{ik}-g_{ij})+(b+z_i(v_{ik}-v_{ij}))^\top
 (M+z_i(U_{ik}-U_{ij}))^{-1}(b+z_i(v_{ik}-v_{ij})).
$$
The gains on the right are evaluated at the incumbent response. The bound remains valid if the alternative is negative there since the tangent is taken at the old positive gain. We screen with this upper bound and solve remaining positive-domain subproblems, alternating with best choices at the common response. The phase-one solver uses a common margin and a logarithmic barrier. Independent starts include the nearest targets. If their linear terms have full row rank, a direction with strictly positive inner products exists by interpolation, and a sufficiently short step gives a feasible start. We check both signs and residuals. A checked one-change optimum does not imply a global optimum.

**First bank, local response before updating the native model.** The reference sum-minimizing assignment leaves 11 of 46 cases with nonpositive net gain at its chosen response. Three remain nonpositive if its share of retention is removed from the comparison and two fail to improve even relative to their own branch without that charge. Holding assignments fixed and refitting specifically to *maximize* the worst normalized gain gives the following numerical intervals. Normalization is always by the individual potential with the original 192-dimensional response and charge. When the charge changes, keep this denominator fixed.

| Fixed choice | Max-min gain, 192 dimensions | Numerical upper bound in all 1,026 dimensions | Max-min at half the charge, approximate |
|---|---:|---:|---:|
| Joint sum criterion | [−0.157043, −0.157041] | −0.150708 | +0.03591 |
| Independent | [−0.225452, −0.225447] | −0.218162 | −0.01898 |
| Nearest | [+0.088222, +0.088223] | +0.091720 | +0.13518 |
| Positive-gain selection | [+0.090473, +0.090475] | +0.094393 | +0.14403 |

The independent upper witness even has a three-case subset with a negative full-space upper bound (−0.10157). The three-case witness found for the joint summed-loss assignment certifies negativity only in the 192-coordinate model, so use its full witness for the larger model. The procedure changed 10 joint choices. At the geometric-mean solution the minimum normalized gain is 0.033065, and the geometric mean is 0.149149. The charged total error rises from 58.96194 to 65.79433. The same positive-gain choices would have a summed error 60.22201 if refit solely to reduce that sum. The response maximizing their worst-case progress is a third distinct fit. Small differences against the nearest-choice control are important and require an actual driving check.

The [casewise gains](../results/surrogate_gains.csv) and [numerical summaries](../results/learnability.json) retain both parameters of the margin brackets. The [reference code](../reference/margins.py) evaluates primal and dual witnesses for a user-supplied design. Recomputing the expanded witness requires the original private response matrices. The bounds use numerical linear solves. Residual checks alone give no directed rounding guarantee.

## 3. A sharp asymptotic gap for the positive-gain objective

For the next theorem only, consider an unrestricted two-dimensional response after whitening. Every menu has two endpoints satisfying $D_{i,+}=D_{i,-}=d_i,\ q_{i,\pm}=\pm v_i,\ \|v_i\|=1,\ U_{i,\pm}=I_2$. Require every other branch to be pointwise dominated by the larger endpoint gain at every $w$. Hence the matched gain is exactly $2|v_i^\top w|-\|w\|^2$ and $r_i=1$. For an explicit realization of the four choices of Theorem 23 when $n\ge2$, set $B=I,\ a=\sqrt{1-1/n},\ A=[aI\,;\,0]$ with a zero last row. For each signed choice $q\in\{v_i,-\epsilon v_i,\epsilon v_i,-v_i\}$, with $0\le\epsilon<1$, use target $(q/a,\sqrt{1-\|q\|^2}/a)$. Then $D=1/a^2,\ A^\top y=q,\ U=I$. Let $N_n(\Phi)$ be the best single-response geometric mean of strictly positive gains for axes $\Phi$, and let $\overline N_n(\Phi)$ maximize the geometric mean of strictly positive *expected* gains with labels chosen after observing the response. Individual draws may have negative gains. The lottery appears only in this diagnostic.

**Theorem 24.** For the centered endpoint gains specified above, over all projective axes on the circle including repetitions, as $n\to\infty$,
$$
  \sup_{\Phi}\frac{\overline N_n(\Phi)}{N_n(\Phi)}
     = \left(\frac{4}{\pi^3}+o(1)\right)n .
$$
Equally spaced axes attain the leading constant. Every asymptotically extremizing sequence has empirical axes converging weakly to the uniform measure. The result concerns the gain criterion above. The different quadratic growth in Theorem 23 is for minimum expected progress.

**Proof.** Use the projective circle of circumference $\pi$, with normalized Lebesgue measure $\lambda$. Rotate every $v_i$ by a right angle and denote its zero-projection axis by $\phi_i$. A response of length $r$ in direction $x$, matched to its better endpoint, obtains gain $r(2|\sin(x-\phi_i)|-r)$. Define $N_n$ by maximizing the geometric mean of these gains on their common positive domain. It is always positive for finite $n$ by avoiding finitely many zeros. Take Borel probability laws with finite second moment. A law of infinite second moment cannot give positive expectations because every gain is at most $2-\|w\|^2/2$. Replacing responses of norm at least two by zero weakly increases every matched gain. Thus expected matched gain vectors fill the convex hull of the continuous image of the compact closed disk of radius two, as far as the maximization is concerned. The hull is compact and every point uses at most $n+1$ atoms by Carathéodory. On the image or its hull maximize the product of positive parts. A strictly positive candidate exists, so an optimizer is feasible. For one fixed assignment Jensen bounds each expected gain by the gain at the mean response. Optimizing the assignment as well, this gives the pure value since Dirac laws are allowed. Write $\mu_n=n^{-1}\sum_i\delta_{\phi_i}$ and let
$$
 U(x)=\int \log(2|\sin(x-y)|)\,d\mu(y),\qquad
 H(x)=\frac{\pi}{2}\int|\sin(x-y)|\,d\mu(y)
$$
for any weak subsequential limit $\mu$. The logarithmic kernel $k(x)=\log(2|\sin x|)$ is integrable by its local logarithmic singularity. For any probability $\sigma$, Tonelli gives $\iint |k(x-y)|\,d\lambda(x)d\sigma(y)=\|k\|_1$. The first potential therefore exists almost everywhere and is integrable. For $1/2\le a<1$, $2\sin^2 x\le |1-ae^{2ix}|^2\le4$, so $\log2+|\log|\sin x||$ dominates the absolute logarithm of the modulus almost everywhere. The absolutely convergent power series of $\log(1-ae^{2ix})$ at fixed $a$, followed by taking real parts and dominated convergence as $a\uparrow1$, gives zero mean and the Fourier coefficients used below. Convolution uses Fubini by the same norm identity. The second kernel is continuous and its translates are compact in the uniform norm. A finite sup-norm net then upgrades weak convergence to uniform convergence of these convolutions. The arithmetic mean upper bounds the geometric mean of expected gains, and the arithmetic mean of one draw is a scalar quadratic in $r$. Maximizing that quadratic and using uniform convergence of convolution with a continuous kernel gives
$$
 \limsup \overline N_n\le \frac4{\pi^2}\|H\|_\infty^2.
$$

**A local density constraint.** Pass further to a subsequence where $nN_n/\pi\to S\in[0,\infty]$. The case $S=\infty$ gives zero ratio after division by $n$. For finite $S$, let $\rho$ be the density of the absolutely continuous part of $\mu$ relative to $\lambda$. We show
$$
 S>0,\qquad \rho(x)\ge e^{U(x)}/S\quad\text{for a.e. }x.
$$
Fix $\alpha>0$ and $r_n=\pi\alpha/n$. Let $B_n$ be the union of arcs where at least one $2|\sin(x-\phi_i)|\le r_n$. Define $k_r(x)$ to be $\log(2|\sin x|-r)$ where its argument is positive and zero elsewhere. As $r\downarrow0$, $k_r\to k_0$ in $L^1(\lambda)$. Away from the zeros this is uniform, and near a zero the substitution $z=2|\sin x|$ reduces it to continuity of translation of a locally integrable logarithm with a bounded Jacobian. Also $k_0*\mu_n\to k_0*\mu$ in $L^1$, by approximating $k_0$ in that norm by continuous functions and using weak convergence. Consequently $k_{r_n}*\mu_n\to U$ in measure.

Outside $B_n$ the response $r_n$ is feasible, so
$$
 \exp((k_{r_n}*\mu_n)(x))\le N_n/r_n .
$$
Thus on $\{e^U>S/\alpha\}$ the portion missed by $B_n$ has measure tending to zero, by first taking a fixed positive slack then sending it to zero. For any nonnegative continuous test function $f$, bound the integral over $B_n$ by the sum over its $n$ arcs, each of normalized length $2\arcsin(r_n/2)/\pi$. Uniform continuity gives
$$
 \int_{\{e^U>S/\alpha\}}f\,d\lambda\le
 \liminf\int_{B_n} f\,d\lambda \le
 \limsup\int_{B_n} f\,d\lambda \le \alpha\int f\,d\mu .
$$
Taking $f=1$ and $\alpha<1$ excludes $S=0$. Taking Radon–Nikodym densities for positive rational $\alpha$ simultaneously gives the stated lower bound. Since $\int U\,d\lambda=0$, integration and Jensen imply $S\ge1$.

**The angular average is constrained by the same density.** Put $c=1/S$. We need $\|H\|_\infty^2\le S$, since otherwise a nonuniform bank could also increase the relaxed numerator enough to defeat the desired constant. The measure
$$
 \nu=\mu-c(1+U)\lambda
$$
is nonnegative, because $e^U\ge1+U$, and has total mass $1-c$. Use Fourier characters $e^{2ikx}$. At nonzero integer $k$, the Fourier multipliers of $\log(2|\sin x|)$ and $(\pi/2)|\sin x|$ are respectively $-1/(2|k|)$ and $-1/(4k^2-1)$. The first follows by expanding $\log|1-ae^{2ix}|$ for $a<1$ and passing to the integrable boundary limit. The second follows by direct integration. Hence
$$
 H=1+F_c*\nu,\quad
 F_c(x)=-2\sum_{k\ge1}\frac{2k}{(2k+c)(4k^2-1)}\cos(2kx).
$$
This series is absolutely convergent. Its maximum is at $\pi/2$. Indeed the positive coefficients without the factor 2 are values of a Laplace transform at $2k$, since
$$
 \frac{z}{(z+c)(z^2-1)}
 =\frac{1}{z+c}\frac12\left(\frac1{z-1}+\frac1{z+1}\right), \qquad z>1 .
$$
The positive density is the convolution on the positive half-line of $e^{-ct}$ with $\cosh t$. Integration of the geometric cosine series is justified by absolute summability. For each ratio $a=e^{-2t}\in(0,1)$, the real part of $ae^{2ix}/(1-ae^{2ix})$ is increasing in $\cos(2x)$. The minus sign gives the claimed maximum. There the alternating sum is bounded by its first term. It follows that
$$
 \|H\|_\infty\le1+(1-c)\frac{4}{3(2+c)}\le c^{-1/2},
$$
strictly if $c<1$, using $4\sqrt c+c<6$. Combining the two estimates bounds every subsequential limit of $\overline N_n/(nN_n)$ by $4/\pi^3$. For equality $c=1$, making $\nu=0$. The Fourier coefficients of $\nu$ off zero are $(1+1/(2|k|))\widehat\mu(k)$, so all nonzero coefficients of $\mu$ vanish. This gives the asserted uniqueness of the limiting distribution.

**Sharpness.** For equal spacing, feasible $r$ obeys $r<2\sin(\pi/(2n))$. The factorization of $z^n-1$ gives $\prod_i 2|\sin(x-\phi_i)|\le2$. Dropping the subtractions inside the product therefore yields $N_n\le 2\sin(\pi/(2n))2^{1/n}$. The preceding density argument implies $N_n\sim\pi/n$. A uniform lottery over the $n$ midpoint directions, each of length $1/(n\sin(\pi/(2n)))$, gives each case expected gain $1/(n\sin(\pi/(2n)))^2\to4/\pi^2$ by the sine sum in Theorem 23. This proves both assertions.

**Prior work boundary.** The equal-spacing *lower bound for the numerator-free pure problem* also follows at fixed radius by [Hardin, Kendall and Saff, Theorem 1](https://arxiv.org/abs/1208.5261). Radii $r\ge2$ are infeasible. For $0<r<2$, double the angles and use the decreasing convex potential $-\log(\sin(d/2)-r/2)$ on its finite interval, extended by $+\infty$ below it. Equivalently extend first by tangent lines at points tending to the singularity from above and pass to the limit on the compact circle. These continuous decreasing convex extensions increase pointwise to the extended potential by convexity. Their sums have minima tending to the limiting minimum, since otherwise a fixed intermediate sublevel would give nested nonempty closed sets with empty intersection. This also covers a limiting sum infinite everywhere. This does not alone control the mixed-to-pure ratio, because the mixed value also varies with the axes. The density argument and the relation between its two potentials address that issue. Publication priority and usefulness to the neural student remain separate questions.

## 4. Why centering matters

**Counterexample.** With unequal initial costs there is no finite upper bound on the ratio even for any fixed $n=3m$ with $m\ge1$, while keeping endpoint curvature, slopes and unit potentials unchanged. Repeat $m$ copies of the three unit vectors $v_1,v_2,v_3$ spaced $120^\circ$ apart. Use $a,A,B$ as above and two targets $(v_i/a,0)$ and $(-v_i/a,\sqrt{1-\eta})$ for $0<\eta<1$. The two offsets are $0$ and $-1+\eta$. At $w=-(1-\eta)v_1$, choose the minus label for the first case and plus for the other two. All three gains equal $\eta-\eta^2>0$. Every feasible response must use at least one minus label per triple since the three plus slopes sum to zero. Completing the square bounds that minus gain by $\eta$ and every gain by one, so $0<N_n\le\eta^{1/3}$. Draw uniformly from $w=-2v_j/3$ for $j=1,2,3$, choosing minus only on index $j$ in each triple. The three outcomes per case are $-1/9+\eta,2/9,2/9$. Thus $\overline N_n\ge(1+3\eta)/9$ and the ratio diverges as $\eta\downarrow0$. The calculation uses the same expected-gain criterion on these uncentered menus. It rules out applying the centered ratio to an arbitrary set of successful recoveries. Section 2 uses the actual offsets throughout.
