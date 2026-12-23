# Which demonstrations deserve extra simulator calls?

[Research overview](../README.md) · [Empirical checks](../MECHANISM.md) · [Rendering costs](RENDER.md) · [Reference calculation](../reference/probes.py)

## 1. The question

A privileged planner may reach the goal with many different entry times and teams. A useful further call is to resume from one prefix, let the student act for one decision interval, then resume the planned team. A pass certifies that *this* single deviation is tolerated by *that* continuation. When a control is easy now, an earlier intervention might still be best after refitting a common student elsewhere. We study when a fixed number of such calls per successful path can preserve the value of the whole supervision library.

An intervention is one indivisible trace $b=(\tau,\sigma)$ in a finite nonempty menu for a case. The trace includes its required preceding behavior. Index its testable decisions by $j=1,\dots,m_b$. The schedule includes any changes of expert. Each test is specific to this entire prefix and subsequent calendar. No shared answer across paths is presumed. At deployment the policy depends only on its observations. We distinguish this test-time condition from the privileged simulator used to generate and filter demonstrations.

Consider first one trace with potential errors $E\subseteq[m]$. At a tested coordinate $j$, an error means exactly the reference student substitution at that decision. For a singleton error the continuation is the same as in the test. The set of potential errors can have arbitrary dependence. After another error earlier in the trace the outcome is unconstrained. Decisions never reached can be encoded as absent. For an ideal latent error model this assumption specifies the response to zero or one error and deliberately makes no promises beyond it. Write $p_j\ge0$ for marginal **upper bounds**. The set of all singleton interventions the team could absorb is $G$, unobserved until probed. A revealed subset $B\subseteq G$ is all the positive information used for certification. A negative observation is a failed singleton. Untested singletons remain unconstrained.

## 2. The cost of unverified cooperation

**Lemma 27.1 (marginal ambiguity).** The largest failure probability compatible with $B$, all negative singleton tests and the marginal upper bounds is
$$
 \min(1,R_B(p)),\qquad
 R_B(p)=Q-\max\{\max_{j\in B} p_j,\ \tfrac12\sum_{j\in B}p_j\},\quad Q=\sum_j p_j,
$$
where a maximum over the empty set of nonnegative numbers is zero. No monotonicity of actual success under inclusions is assumed. In particular two successful tests can remove only the *larger* marginal from a sharp upper bound.

**Proof.** It is permissible in the worst completion to fail whenever some unverified error occurs or at least two errors occur in $B$. The union bound outside $B$ contributes $Q-Q_B$, where $Q_B$ is the sum over $B$. Within $B$, two errors require at least one other than an index of largest mass $M$ and at least two counted in total. Hence the remaining capacity is at most $\min(Q_B-M,Q_B/2)$. Both bounds are attained before the probability cap by placing disjoint singleton masses outside $B$ and disjoint atoms with two indices inside $B$. For $M\ge Q_B/2$ pair all remaining mass with the largest coordinate. For $0<M<Q_B/2$, partition a circle of circumference $Q_B$ into consecutive arcs of those lengths. Pair antipodal points through half the circumference, with Lebesgue measure as the atom weight. Each arc appears at its prescribed marginal. Zero mass needs no pairing. If capacity exceeds one scale all atoms down together. Otherwise add the remaining probability at the empty set. This construction respects marginal upper bounds and every tested singleton. This step specializes classical sharp bounds for dependent events. See the treatment of the Hailperin program and the Rüger bounds in [Ramachandra and Natarajan](https://arxiv.org/abs/2006.00516).

For an arbitrary family of verified successful omission sets including the empty set, the same argument gives the capped fractional packing on inclusion-minimal unverified nonempty sets. Assign each potentially failed draw to a minimal unverified subset, reducing each marginal. Conversely use the packing itself as the atoms and declare all unverified sets failures, respecting known negatives. Known successful supersets do not invalidate the construction since none is given mass. Thus safe singleton substitutions cannot simply be spliced together.

A useful distinction concerns recovery at a given clock. Two programs can agree on the prefix, the chosen expert action, the student's substitute and the nominal success. Hidden contacts or a later change of expert can make only one successor recover. Even the action-value label at this decision is then a property of the entire intervention. Section 2 of the [diagnostic analysis](../MECHANISM.md) checks this dependence against recorded simulator runs.

## 3. What the learner optimizes

Work with the uncapped cost $R_B$. It is an exposure objective and agrees with the sharp probability bound when $Q\le1$. All the following optimization results use this homogeneous objective, without capping or asserting calibration. One can scale all costs on bounded domains to make the probability interpretation literal.

For a common response $w$, suppose
$$
 p_{ibj}(w)=\|A_{ibj}w-y_{ibj}\|^2,\qquad
 F(\mathcal B)=\min_{w,\,b_i\in M_i}
 H(w,(b_i))+\sum_i R_{B_{ib_i}}(p_{ib_i}(w)).
$$
Here $M_i$ are finite menus, $H$ is a nonnegative known penalty including preservation of earlier behavior and original successes, and $\mathcal B=(B_{ib})$. Assume the minima exist. Infima work in the pointwise bounds as well. Student observations enter the matrices, while the labels can depend on privileged information. All probe outcomes are exogenous, defined using the *reference* policy. This is essential. The tests give no direct control on new types of error after optimization.

For each trajectory the robust term is the minimum of ordinary weighted costs, using all decisions, omitting exactly one verified decision or halving all verified decisions. Apply a discount only to the covered decision loss, never to an anchor in $H$. All remaining controls and the observations used to learn them come from the same trace. This turns verified recovery into extra finite choices for the original shared fit. It does not assemble a physical trace with several untested omissions. For at most two positive tests one omitted decision suffices. Ignoring the verification outcomes is a trimmed-loss control. A predictor of critical states alone does not specify how to trade off two interventions under joint refitting.

We compare a deterministic adaptive algorithm asking at most $k\ge0$ tests **per candidate trajectory**, then refitting with the certified sets, to an oracle with all singleton answers. Its ratio is $F(\mathcal B)/F(\mathcal G)$, restricted to positive oracle values. All costs, matrices, menus, and penalties are visible before querying. Only the singleton outcomes are hidden. The ratio concerns the best certified value after the questions. It does not charge computation for solving the finite optimization, which can be expensive. It does not compare to the physical probability of a driving failure.

## 4. A sharp effect of a shared student

**Theorem 27 (budget of counterfactual tests).** Let $r\ge1$ be an integer bound on the rank of the vertically stacked augmented rows $[A_{ibj},-y_{ibj}]$ of each trajectory separately. There is no common bound on horizon or finite menu size. In the isolated problem each case fits a separate unrestricted affine response, $H$ is a sum of per-case, per-candidate squares of affine maps in that case's parameter, and the rank bound includes those penalty rows. In the coupled problem the parameter is shared. It suffices to bound the testable rows by $r$ there. The sharp minimax factors are
$$
\begin{array}{c|cc}
 &k<r&k\ge r\\
 \text{isolated}&+\infty&2\\
 \text{one shared response}&+\infty&
   \max\{2,(k+1)/(k+1-r)\}.
\end{array}
$$
The coupled lower bound already uses two cases, quadratic losses and a shared linear student. It holds even with no additional penalty. The comparison at $k=r$ is between 2 and $r+1$ for $r\ge 2$. The unbounded horizon is relevant for the factor 2. If all coordinates on all paths can be queried the ratio is exactly one. The rank in this theorem can be high. The small-query engineering test needs separate, data-dependent diagnostics.

### Proof of the coupled upper bound

For this upper bound assume $k\ge r$. For a path stack $L_j=[A_j,-y_j]$ into $L$ and let $C=L^\top L$. For a nonzero stack define
$$
 l_j=\sup_{z:\,Lz\ne0}\frac{\|L_jz\|^2}{\|Lz\|^2}
 =\lambda_{\max}(L_j C^\dagger L_j^\top).
$$
Use zero for the zero stack. Restricting to the range of $C$ proves the formula. Bounding each top eigenvalue by the trace gives $\sum_j l_j\le\operatorname{rank} C\le r$. Query the largest $k$ of these numbers, or all when fewer. For every possible common response each unqueried $p_j\le rQ/(k+1)$. If the full maximum discount uses a queried coordinate there is no loss. If it uses the half-sum, the oracle pays at least $Q/2$. In the remaining case the oracle pays at least $(1-r/(k+1))Q$. The limited procedure never pays more than $Q$. This is a simultaneous inequality on *every* candidate and response. Add the common penalty and evaluate at the oracle choice. The bound therefore survives arbitrary coupling of cases through the shared learner.

### Proof of the isolated upper bound

For this upper bound assume $k\ge r$. Take one candidate including its penalty rows and write its all-charged optimum as $V=\min_w\|Aw-y\|^2$. If $V=0$ all certified values vanish on this candidate. Otherwise the augmented rank equals $1+\operatorname{rank}A$, so the design rank is at most $r-1$. Let $e=Aw_0-y$ be an optimal residual and $P=A(A^\top A)^\dagger A^\top$. For a test block $j$ let $h_j=\lambda_{\max}(P_{jj})$. Define $s_j=1-V_{-j}/V$, where $V_{-j}$ is the fully refitted optimum with that block removed, keeping every penalty. The bound
$$
 (1-h_j)s_j\le \|e_j\|^2/V
$$
is automatic when $h_j=1$. Otherwise any displacement of the fitted output is $a\in\operatorname{col}A$. Since $e\perp a$, its improvement after dropping $j$ is $\|e_j+a_j\|^2-\|a\|^2$, bounded by $(\|e_j\|+\sqrt{h_j}\|a\|)^2-\|a\|^2$. The maximum is $\|e_j\|^2/(1-h_j)$. Query the $k$ largest $s_j$. If there is an untested coordinate, its improvement fraction is at most $1/(k+2-r)$, since the largest $k+1$ fractions satisfy $\sum s_j(1-h_j)\le1$ and $\sum h_j\le r-1$. At $k\ge r$ the fraction is at most one half. If the oracle halves several blocks, the resulting optimum is at least $V/2$ as well. The limited selector can retain every queried full deletion and can always pay $V$. Minimize over the menu and add separate cases.

### Lower bounds and a timing-by-team realization

For $k<r$ use one trajectory with $r$ scalar residuals ranging over the affine hyperplane $\sum x_j=1$. This is an affine regression with $r-1$ free parameters. Add an untested constant square $\epsilon>0$ to the penalty. The augmented rank is $r$. Feed only negative answers. Declare just one unqueried singleton safe. The limited cost is $1/r+\epsilon$, whereas its oracle can fit all residuals except the omitted one and pay $\epsilon$. The transcript is identical under this completion. This gives both unbounded lower bounds. A constant positive penalty can also be realized by a second, forced case with no safe singleton.

For any fixed budget take $m$ equal nonzero constant residuals, all omissions individually safe. For $m>\max(2,k)$ the factor is at least $2(1-\max(1,k/2)/m)$, tending to two. These examples need rank one.

For the remaining lower bound set $m=k+1>r$. Choose an $m\times r$ real isometry $U$ with every row of squared norm $h=r/m$. For example take orthonormal sine and cosine pairs of the real discrete Fourier basis, adding the constant column for odd $r$. Enough pairs exist because $r<m$. Write $v_j=U_{j,:}^\top/\sqrt h$. In the first scene a single candidate has residuals $Uw$. In the second, alternative interventions target the unit directions $v_i$, with cost $\lambda\|w-v_i\|^2$ split into $r$ scalar testable decisions. These second-scene singletons are all fatal. There is no extra penalty, so the very same lower bound holds if both models must count all penalty rows in the rank. Both paths have augmented rank at most $r$. Give negative answers to all probes. For some $j$ the first scene has not tested coordinate $j$. Complete the table by making only that omission safe. Without it the best shared cost is $\lambda/(1+\lambda)$. With it, use context $j$ and optimize along $v_j$. The cost is $\lambda(1-h)/(\lambda+1-h)$ because the first scene now has curvature $I-hv_jv_j^\top$. This is the global oracle cost since the curvature is at least $(1-h)I$ and every contextual target is unit length. The ratio tends to $1/(1-h)$ as $\lambda$ grows. The lower bound applies even to adaptive deterministic probes with all candidate loss functions available. If desired the minimizing responses in the lower bound belong to the unit ball, on which a common rescaling makes all marginal sums at most one.

At the first nontrivial full two-by-two instance take $k=r=3$ and $v_{a,b}=(1,a,b)/\sqrt3$ for $a,b\in\{-1,1\}$. Here $U$ has rows $(1,a,b)/2$. The context's target is additive in an early versus late takeover and in two cooperation plans. Both decisions can be genuine. Consider an ideal simulator with a waiting prefix, with harmless stage markers at two possible entry ticks followed by a choice of partner. The privileged team's early or late action stores the bit $a$, the chosen partner stores $b$. After the later tick both marks are hidden from the student. Three scalar obligations at common observation slots have targets $1/\sqrt3,a/\sqrt3,b/\sqrt3$. The student outputs $w_1,w_2,w_3$ at those slots. Assign zero learning charge to the staging ticks. The other scene uses the four indicated linear combinations of the same outputs with zero targets. A latent monitor can fail upon a designated substitute action except at the one hidden recoverable position, and can fail on every double error. The nominal trajectories all succeed. This realizes the loss and information model, without interpreting fitted squares as the probability of a real actuator error. The identity of the one tolerable decision can change both optimal time and team in a *different* case. If a separate parameter is fitted in each scene, the amplification in this example disappears. Both independent costs then vanish, so the example makes no ratio claim about those independent costs.


## 5. The interaction of the two supervision decisions

**Proposition 28 (a crossed experiment on the required information).** In the two-by-two example, revealing which takeover clock is allowed *or* revealing which team is allowed, before requesting the three tests, reduces the limiting worst-case factor from 4 to at most $12/11$. This concerns leaving one axis fixed, so the oracle and the learner have the same restricted menu. It is not a statement that removing useful interventions improves the task. Consider only uncertainty about the four focal singleton labels. The context is known to be rigid.

**Proof.** The full-menu minimax factor tends to 4 from the construction and upper bound in Theorem 27. For either restricted pair $I$, probe the two focal coordinates in $I$ and any other one. As $\lambda\to\infty$, the objective approaches its value at each allowed $w=v_i$ for $i\in I$. To see this, a candidate can pay at most one by setting $w=v_i$. Hence optimal choices satisfy $\|w-v_i\|\le1/\sqrt{\lambda}$ for their chosen $i$, and continuity and finiteness give uniform convergence over the finite menus and all answer tables. For this context the masses are $3/4$ at $i$ and $1/12$ elsewhere. If any allowed position is safe it is queried, and both costs converge to $1/4$, since no other response at an allowed center improves this. Otherwise every oracle discount is at most $\max(1/12,2/24)=1/12$. The worst quotient is at most $12/11$. If just the missed outside position is safe this quotient is attained by the indicated rule. To see minimax tightness against adaptive rules, answer negatively along their query path. An untested singleton in $I$ yields the larger quotient 4, and an untested position outside yields $12/11$. This proves the exact limiting value. All four nominally successful choices remain additive in their staging bits throughout the construction.

The same two-by-two game has limiting **randomized** minimax factors $7/4$ with both axes open and $71/68$ with only one open, against an answer table fixed before the algorithm's randomization. We mean the ratio of expected certified objective to the oracle objective. In the full game, when there is any safe coordinate the oracle achieves $1/4$ in the limit. Omitting a uniformly random coordinate can miss every safe coordinate only when there is a single one, with probability $1/4$. A uniform prior on the four singleton tables gives the matching lower bound by the all-negative transcript. With one axis open, query both allowed indices and randomly choose one outside. This has excess quotient at most $1/22$. In the negative transcript let the probabilities of missing each of the two allowed and two outside positions be $p_1,p_2,q_1,q_2$. A singleton table gives excess $3p_i$ or $q_i/11$, respectively. Thus the best minimax excess against singleton tables is
$$
 \frac{1}{2/3+22}=\frac{3}{68}.
$$
To attain it, miss each allowed index with probability $1/68$, and each outside index with probability $33/68$. With at least two safe coordinates it cannot miss all of them. If it misses a safe allowed coordinate but sees another safe outside coordinate, the limiting excess is $(11/12)/(1/4)-1=8/3$, which is smaller than the excess 3 when it misses the only safe one. Two safe outside and no allowed safe coordinate have discount $1/12$ whether one or two are seen. Thus the sharper bound is attained also on the complete game.

## 6. Which questions can be screened without knowing the oracle student?

The theorem gives a worst-case rank threshold. Two other statements are useful when that bound is vacuous.

**Proposition 29 (one uncertainty block).** Fix all known information outside one path. Allow arbitrary simultaneous reassignment and refitting of the common student in every cost below. Let $V$ be the optimum when that path has no verified singleton. Let $V_j$ be the optimum when its only verified coordinate is $j$. These definitions include the possibility of choosing another path. Assume $V>0$ and all $V_j>0$. Order the coordinates by increasing $V_j$. With $k<m$ probes the optimal worst-case factor over all hidden safe sets is in
$$
  [V/V_{(k+1)},\,\max\{2,V/V_{(k+1)}\}].
$$
The upper bound uses the first $k$ in this order. The lower bound applies even to deterministic adaptive procedures. If at most one coordinate can be safe the lower bound is exact. If the unknowns are distributed over many paths this result does not permit adding the individual gains.

**Proof.** Follow negative answers. Some one of the first $k+1$ coordinates remains untested, and making just that coordinate safe gives the lower bound. At the oracle decision the discount takes one of three forms. With no discount the known optimum is attainable. With a single omission the corresponding $V_j$ equals the oracle optimum by testing the oracle decision in that problem, and by monotonicity in the reverse direction. If it was asked this value is available. Otherwise $V_j\ge V_{(k+1)}$. With a half-sum the fully charged cost at the oracle decision is at most twice its discounted cost. These cases prove the upper bound. When only a singleton is possible the last case is unnecessary.

**Proposition 30 (simultaneous data-dependent certificate).** Allocate any nonnegative known penalties to their respective paths so the sum does not exceed the penalty for any selected set and response. For the statement by suprema each allocation may be any known nonnegative function of the path and common response. For the subsequent eigenvalue calculation assume in addition that each allocation is a sum of squares of known affine maps on the whole response space. Include those squares as untestable rows in the stack. A nonquadratic part can be left unallocated. For path $b$ let $U$ be its set of untested indices and set
$$
 \mu_b=\max_{j\in U}\sup_w p_j(w)/Q'(w),\qquad
 t_b=\sup_w\sum_{j\in U}p_j(w)/Q'(w)
$$
with $Q'$ the fully charged path cost including its allocation. Use zero for zero-over-zero and for both quantities when $U$ is empty. Under that additional sum-of-squares assumption, the largest generalized eigenvalues on the range of the augmented total Gram matrix from Theorem 27 give these suprema for unrestricted affine responses by homogenizing, using continuity to approximate directions having last coordinate zero. For restricted response sets they remain upper bounds. Then
$$
 F(\mathcal B)\le
 \max_b\max\{1/(1-\mu_b),1+t_b\}\,F(\mathcal G),
$$
interpreting a value of one for $\mu_b$ as giving no finite bound. If new information about what is safe is known, replace $U$ by the still potentially safe, untested indices.

**Proof.** Only a full discount that uses an untested coordinate or the half-sum can lose value. The former costs at least $(1-\mu_b)Q'$ in the oracle. In the latter case already verified coordinates can recover their own half-sum, so the excess is at most $t_bQ'/2$ while the oracle pays at least $Q'/2$. Apply the comparison at the jointly optimal response, add any unallocated common costs and minimize. No independence assumption, threshold on student size or common rank estimate is required.

The practical preview orders questions by residual after a shared fit. This is computationally simpler than repeated global refitting. It is **not** the minimax prescription of Proposition 29. The context-free leverage rule in Theorem 27 and a local refit rule are separate controls. Neither a successful one-step intervention nor the mathematical uncertainty model establishes that a deep policy has the assumed conditional law of errors. The value of this abstraction rests on its predictions for search and training. The early two-by-two decision and subsequent driving comparisons must be distinguished.

**Connection to implementation.** The committed query runs use at most one full discount on an accepted trajectory. The half-sum alternative is included only in the theory and reference calculation. The tested policies can query up to four decisions per case across two candidates. The horizon-free minimax ratio for $k$ tests per candidate is not a numerical guarantee for those policies. Empirical cost certificates are derived separately in the [numerical note](CERTIFICATES.md).
