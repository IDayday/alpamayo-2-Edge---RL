# Which successful interventions must be rendered for one student?

[Research overview](../README.md) · [Main theory](CORE.md) · [Measured screening costs](../RESULTS.md)

## R1. Two kinds of simulation expense

A cheap search can already certify many successful interventions by running privileged planners without rendering camera histories. A second expense is obtaining the conditioned student inputs on the continuation after the takeover. Which of these continuations must be acquired? A different expense, asking if the continuation survives a given student action, is treated in the [note on counterfactual tests](PROBES.md). Here we study only the former. The unit of acquisition is one whole continuation. An acquisition makes its entire training loss available. There is no teacher call at inference. Rendering, student encoding and the choice of supervision are distinct costs.

## R2. Model and information

There are finitely many cases and a finite nonempty set of already available successful demonstrations for each. The parameter $w\in\mathbb R^d$ is shared. A continuous common penalty $R$ has bounded sublevel sets and is bounded below by $\eta>0$. For case $i$, the best available loss at that parameter is $d_i(w)=\min_s f_{is}(w)$. Candidate $e$ of this case, specified by takeover and expert program, has visible loss $g_e(w)$ and hidden tail $h_e(w)$, with total $g_e+h_e$. All loss terms are continuous and nonnegative. Each term is fixed when its observation is revealed. A final choice of a demonstration requires prior acquisition. No averaging across demonstrations within a case is allowed. Let $E_i$ be finite, pairwise disjoint sets of pending labels. For $S\subseteq E=\bigcup_i E_i$, write
$$
 C_S(w)=R(w)+\sum_i\min\left\{d_i(w),\min_{e\in S\cap E_i}g_e(w)\right\},
 \qquad D=\min_w C_\varnothing(w).
$$
The minimum over an empty subset is $+\infty$. Let $F(S;h)$ be the minimum over $w$ of the same expression with the actual $g_e+h_e$ for $e\in S$. This is the exact response after purchasing $S$. Finite minima, continuity, nonnegative losses and the common penalty ensure attainment and positive values.

By default the hidden class contains all independent assignments of sums of squares of affine maps, allowing arbitrary finite coefficients and as many rows as needed. It may include other continuous nonnegative functions. In particular we can assign a different constant or quadratic to each pending continuation. No stochastic independence is required. Fixed duplicated sensor histories or bounded future residuals restrict this class. The common coordinates and visible losses must be frozen without conditioning on the unseen inputs. More restrictive classes preserve the upper bounds below, but need not preserve tightness.

## R3. Exact cost of simultaneous screening

**Theorem 31.** For any subset $B\subseteq E$ purchased without observing further tails, the exact worst-case ratio is
$$
 \Gamma(B)=\sup_h \frac{F(B;h)}{F(E;h)}
 =\sup_{w,J}\frac{\min\{D,C_{J\cap B}(w)\}}{C_J(w)}. \tag{31}
$$
Here $J$ ranges over sets with at most one pending label per case, including the empty set. The right side is at least one by taking $J=\varnothing$ and an incumbent minimizer. It is finite because $D<\infty$ and the denominator is at least $\eta$.

**Upper bound.** Fix any completion of the table and its globally optimal parameter $w$ and assignment. Let $J$ consist of the pending labels it uses. Choose available labels at ties between available and pending. A chosen pending loss including its tail does at least as well as the cheapest available loss at $w$, and its visible loss does too. With $H=\sum_{e\in J}h_e(w)$, the full value is $C_J(w)+H$. A feasible restricted response can retain all chosen pending labels in $B$, revert the others to the best available label at $w$, or refit the incumbent alone. Thus $F(B;h)\le\min\{D,C_{J\cap B}(w)\}+H$. A positive denominator, $H\ge0$, and a right side of (31) at least one imply the bound.

## R4. Sharpness when future observations constrain the fit

For a fixed $w,J$, give each label in $J$ tail $M\|u-w\|^2$ at response $u$, and all others constant $M$. The full solution costs at most $C_J(w)$. For $M>D$ the restricted minimizer cannot buy a constant penalty in its selected assignment. It either uses no pending label and pays at least $D$, or uses at least one label from $J\cap B$ and satisfies $\|u-w\|\le\sqrt{D/M}$. In the latter case it pays at least $C_{J\cap B}(u)$. Since the latter function is continuous, the lower limit of restricted costs as $M\to\infty$ is at least $\min(D,C_{J\cap B}(w))$. These estimates for each fixed witness give the reverse inequality without interchanging a supremum and a limit.

The two orders of optimization matter. If only arbitrary nonnegative constants can be hidden, the sharp formula instead has $\min_u C_{J\cap B}(u)$ in the numerator and $\min_u C_J(u)$ in the denominator, with a supremum over $J$ only. The upper bound uses the same $J$ from the actual optimal solution. Its visible reoptimized cost is at most $C_J(w)$, and the restricted reoptimized candidate pays at most the visible restricted minimum plus the same total of hidden constants. The lower bound uses zero constants for $J$ and constants greater than $D$ elsewhere.

For example, take $R(w)=\eta+w^2$, two available costs $w^2,1$ and pending visible costs $0,0$, one per case. Buy only the pending label in case two. Hidden constants never make the first label necessary, since $w=0$ is optimal whatever the choices. For the more general class, set both tails to $M(w-\sqrt{\eta})^2$ with $0<\eta<1/2$. At $w=\sqrt{\eta}$ the restricted cost including the common penalty is $3\eta$ and the full cost is $2\eta$. In the limit the optima have ratio $3/2$. For any nonnegative $L$, replacing the first available loss by $Lw^2$ gives a limiting ratio of $(L+2)/2$ as $M\to\infty$ if $(L+1)\eta<1$. Hence the constant-tail analysis can miss an arbitrarily large effect, for instance along $\eta=1/[3(L+1)]$ with increasing $L$, taking the limit in $M$ at each fixed $L$.

## R5. The unique smallest universally sufficient batch

Define the optimistic cost of forcing $e\in E_i$ at a response by
$$
 W_e(w)=R(w)+g_e(w)+\sum_{k\ne i}
 \min\{d_k(w),\min_{a\in E_k}g_a(w)\}.
$$
**Corollary 31a.** Define
$$
 S_*=\{e\in E_i\text{ for some }i:\ \exists w,\ g_e(w)<d_i(w),\ W_e(w)<D\}.
$$
Then $\Gamma(B)=1$ exactly when $B\supseteq S_*$. For the broad hidden class this is the unique smallest universally sufficient batch under inclusion. It is also cheapest for strictly positive additive query costs.

If such an $e$ is missing from $B$, include it in $J$ and include any other pending labels attaining the other strict improvements in $W_e$. Then $C_J(w)=W_e(w)<D$, and removing $e$ strictly raises this value since $J$ contains no substitute pending label in this case. Equation (31) exceeds one. Conversely, if the displayed ratio in (31) exceeds one, $C_J(w)<D$ and deleting $J\setminus B$ increases the cost at $w$. Some deleted label therefore satisfies the strict first inequality and $W_e(w)\le C_J(w)$, proving necessity and sufficiency. The same test in the direction of sufficiency applies to restricted continuous nonnegative tails. No assumption about being able to query a successful trajectory that has not yet been discovered is made.

A conservative, computationally usable exclusion is available. Choose any lower bound $L_{-i}(w)$ for the sum of $R$ and the other optimistic terms and any feasible incumbent cost $\widehat D\ge D$. If numbers $\mu_s\ge0$ satisfy
$$
 L_{-i}(w)+g_e(w)-\widehat D+\sum_s\mu_s(g_e(w)-f_{is}(w))\ge0
 \quad\text{for every } w,
$$
then $e$ cannot satisfy both strict conditions. The left side would be negative at a witness. For quadratic functions a positive semidefinite homogeneous matrix suffices. This is an application of the classical quadratic implication method. Failure to find such a certificate does not imply necessity.

## R6. What sharing changes

**Proposition 31b.** For separate unrestricted responses, when $R=\sum_i R_i(w_i)$ with each penalty continuous, nonnegative and coercive, every local loss depends only on its own response, and the total penalty is bounded below by $\eta$, the optimal worst-case number of queries for deterministic exact recovery is the number of pending labels with
$$
 \min_{w_i}(R_i(w_i)+g_e(w_i))<
 \min_{w_i}(R_i(w_i)+d_i(w_i)).
$$
A static batch achieves it. The right side of this strict comparison is an available alternative regardless of the other cases. This proves sufficiency by nonnegativity of the missing tails. For necessity answer every query with a constant greater than the total incumbent cost. Every omitted label passing the test can then be given zero tail, with all other unqueried labels expensive. The algorithm's feasible purchased choices cannot attain that improvement. Thus adaptive querying gives no worst-case savings here, although it can help on a particular table. The comparison is for another hypothesis class. It is not an instruction to train independent scene policies.

## S1. Two rounds can beat every simultaneous purchase

**Theorem 32.** For any integer $r\ge2$, there is a two-case shared quadratic problem with $r^2+1$ pending continuations, dimension $O(\log r)$, and a Cartesian product of $r$ intervention times and $r$ subsequent programs in one case, such that

- Two adaptive purchases suffice for the exact optimum for every assignment of nonnegative quadratic tails. This worst-case deterministic exact budget is minimal.
- Any deterministic single batch guaranteeing even a factor $6/5$ for every such table must purchase all $r^2+1$ continuations.
- For a randomized single batch that, against every table fixed before its randomness, delivers a factor $6/5$ with probability at least $1-\delta$, the expected number of purchases is at least $(1-\delta)(r^2+1)$, for $0\le\delta\le1$.

The visible curvature operators have uniformly bounded norms. The lower-bound tables also use bounded curvature and bounded target norms. Both timing and program independently modify the target. Only the residual fit is claimed. This is neither a count for a particular simulator nor a rank requirement for its vision model.

## S2. Construction

Use unit vectors $x_a$, $1\le a\le r$, in dimension $d=\lceil 600\log(2r)\rceil$ with all distinct inner products at most $1/10$, meaning $x_a^\top x_b\le1/10$ for $a\ne b$. Independent signs normalized by $\sqrt d$ suffice with positive probability. For a fixed pair the inner product is the mean of $d$ independent signs, hence the probability it exceeds $1/10$ is at most $\exp(-d/200)$ by the bounded-variable Hoeffding inequality. The union bound over fewer than $r^2$ pairs gives a probability less than one. Set
$$
 v_{ab}=(x_a,x_b)/\sqrt2,\qquad
 v_{ab}^\top v_{cd}\le11/20\quad\text{when }(a,b)\ne(c,d).
$$
Time affects the first component and program affects the second. Use a shared $w\in\mathbb R^{2d}$ with $R(w)=1/100+\|w\|^2$. In the timing and program case the available loss is $\|w\|^2/4$. The $r^2$ pending visible losses are $400\|w-v_{ab}\|^2$. In the other case the available loss is 2 and its single pending label has visible loss zero. All these losses are sums of squared affine terms. They describe mismatches on the one shared student, even though all teacher demonstrations are nominally successful. A training instance can represent the two blocks as responses observed at two stages with different prescribed targets, and a trivial always-successful teacher feasibility test. No semantic guarantee about interaction dynamics is needed for this finite-menu construction.

## S3. One observed tail localizes the useful timing and team

First purchase the sole pending label of the second case, whose true cost is $h(w)$. There is no improvement to be obtained from the pending labels of the first case when pairing them with the second case's available loss 2, since the two initial labels at zero attain $2+1/100$. When pairing with $h$, compute
$$
 J(w)=1/100+(5/4)\|w\|^2+h(w),\qquad w_0=\arg\min_w J(w).
$$
Every everywhere-nonnegative quadratic on the entire space is convex, since a negative curvature direction would make it unbounded below. Thus $J(w)-J(w_0)\ge (5/4)\|w-w_0\|^2$, by expansion and stationarity.

An unseen first-case alternative with target $v$ that strictly improves on the best available value must improve on $J(w_0)$. Dropping its nonnegative tail, one needs at some $w$
$$
 (5/4)\|w-w_0\|^2+400\|w-v\|^2<\|w\|^2/4 .
$$
Consequently $w\ne0$, $\|w-w_0\|<\|w\|/\sqrt5$ and $\|w-v\|<\|w\|/40$. In particular $w_0\ne0$. The angle from $w$ to $w_0$ is acute by the first strict bound on distance and its sine is less than $1/\sqrt5$ by perpendicular distance from $w$ to the line through $w_0$. The analogous angle to $v$ is acute with sine below $1/40$. The angular triangle inequality gives
$$
 \angle(w_0,v)<\phi=\arcsin(1/\sqrt5)+\arcsin(1/40).
$$
The angle $\phi$ is acute. Since $\sin\phi=(\sqrt{1599}+2)/(40\sqrt5)<21/(20\sqrt5)$, the cosine of $2\phi$ exceeds $1-2(21/(20\sqrt5))^2=0.559>11/20$. Two different targets in this cone would violate the pairwise bound. Buy the unique possible label if present and solve the revealed problem. If $w_0=0$ no further purchase is needed. Equality of values requires no new label. This is a two-round procedure with at most two purchases.

## S4. A fixed batch has to cover all pairs

For any one particular target $v$, set the second hidden cost to $100\|w-v\|^2$, give the matching first-case label zero tail and every other first-case pending label constant 2. The full solution at $w=v$ costs at most $1+1/100$. Omitting the matching label costs at least
$$
 1/100+\min\{2,(5/4)100/(100+5/4)\}
 =1/100+100/81 .
$$
Indeed the only cheaper-than-2 possibility after subtracting the common constant uses the available first-case loss and the new second-case loss. Its minimum follows by completing the square. Omitting the sole pending label of the second case costs at least $2+1/100$. Both lower bounds exceed $(6/5)(1+1/100)$. Each of these tables therefore requires both the second label and its particular first label even for approximation. The curvature of the hidden terms in these tables is at most 200 and their affine offsets have norm at most 10. The exact worst-case adaptive budget is two. A single deterministic batch covering every such table must include every label. For a randomized batch, each particular label must have marginal inclusion probability at least $1-\delta$ using its associated fixed table. Linear expectation gives the stated lower bound. There is no adaptive choice of the table after seeing the batch.

## S5. Interpretation for the experiment

The difference is driven by the shared response to an observed continuation on a different case. A simultaneous choice can fail even if the visible response targets of time and program are additive. In a budgeted implementation we start with one reveal per case, then repeatedly rank unresolved choices by the change in the total fitted loss if one case switches to its optimistic visible prefix. A batch uses the best unresolved alternatives per case in that ordering. We recompute every selected assignment after the batch. This heuristic does not compute the exact smallest universal set. Equation (31) concerns the cost of a fully specified observation model. The eligible-set test and its relaxation suggest conservative versions, while a fitted one-case replacement can miss jointly beneficial changes. For example, let $R=\eta+w^2$, with two cases having $d_i=1$, $g_i=4(w-\sqrt{3/2})^2$, and $h_i=0$. Completing the square, a forced single replacement costs $\eta+1+(4/5)(3/2)=\eta+11/5>D=\eta+2$. Both replacements cost $\eta+(8/9)(3/2)=\eta+4/3<D$. The experiment counts complete records accessed in a retrospective acquisition problem. Deep training quality, exact planner success, real clock time and generalization are separate measurements.
