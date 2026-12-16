# To do

Story-level edits from the read-through on 2026-12-15, before publishing.
Items 1, 3 and 5 touch the article's claims, so each gets a draft for timv to approve first.

1. **"One Lagrangian" is overstated.** (DONE 2026-12-16.) There are two: 𝓛(π, δ, λ) for the program and
   backprop (not convex), and 𝓛(μ, λ, η) for the linear program (convex). The intro says the
   results "come out of that one calculation", the Usual Story says they "all come from one
   Lagrangian", and the Algorithms intro says "the same Lagrangian", but saddle-point methods
   use the LP one. Fix: where the LP Lagrangian appears, say that μ = δπ carries one into the
   other and the balance multipliers λ are the same in both (that's why "value function" means
   the same thing in evaluation and in optimization). Soften "one Lagrangian" to "one idea".

2. **Saddle-point / PDHG section is the weakest link** (DONE 2026-12-16: recipe moved to an aside.) (333 words of numerical tuning, and the
   tuned method still needs ~5,000 matrix–vector products to value iteration's ~200). Keep a
   short paragraph with the game view and Dai et al.; move the PDHG tuning into an aside or
   into `saddle_lp.py`.

3. **Link the two appearances of the advantage** (DONE): the baseline from rewriting the constraint
   ("Where's the advantage?") and the negated LP slack. One clause in the LP proposition.

4. **Generalizations is uneven.** (CLOSED 2026-12-16: synthetic gradients kept in place; "Other dynamic programs" left as is.) Average reward, entropy and constrained MDPs are mechanical
   applications of the recipe; "Other dynamic programs" and the synthetic-gradients sentence
   are associative. Move synthetic gradients to Further Reading.

5. **Trim the intro by about a third** (DROPPED by timv: a longer intro is fine here.) (433 words before the Usual Story). Keep the thesis and
   the four bullets.

6. **Move the Notation block** (DONE 2026-12-16: collapsed into a "Notation" aside in place.) out of the middle of the first section (it interrupts just as
   the Lagrangian arrives): into the "vectors and matrices" paragraph, or a margin note.

## Abstractions that could unlock more (2026-12-15)

Proposed additions. Formulas checked by hand only: each needs a ✓ test, and timv's yes to
the exact equations, before it goes in.

7. **The envelope theorem** (recommended, but as a framing, not a hammer). The
   [envelope theorem](https://en.wikipedia.org/wiki/Envelope_theorem) says the derivative
   of an optimal value with respect to problem data is the partial derivative of the
   Lagrangian at the optimum. timv's notes read it as *partial optimization*: split the
   variables into a block that is optimized and a block that is differentiated; the old
   Lagrangian story is the case where the optimized block is a step on the Lagrangian
   ([lagrangeprop/general.py](https://github.com/timvieira/notes/blob/master/optimization/constraints/lagrangeprop/general.py);
   FD-checked examples with inequality constraints, including a piecewise-constant problem
   where x*(a) jumps but V*(a) still has a subgradient:
   [envelope_theorem.py](https://github.com/timvieira/notes/blob/master/optimization/constraints/envelope_theorem.py),
   [Evelope-theorem.ipynb](https://github.com/timvieira/notes/blob/master/optimization/constraints/Evelope-theorem.ipynb)).

   Checked numerically (2026-12-15) before relying on it:
   - **Policy gradient theorem** is the degenerate case: for fixed π the feasible set of δ
     is a single point, and the envelope step is the implicit function theorem
     ((I − γP_π) is invertible, so the constraint qualification holds). That is the post's
     current proof. Not named there (it's the adjoint method, already said); instead a
     footnote on the v* "marginal value" claim names the envelope theorem (added 2026-12-15).
   - **dJ*/db(s) = v*(s)** holds always (for b > 0): v* is unique and J* = bᵀv*. FD of the
     LP optimum matches v* to 2e-9. Now a ✓ test on the post's "marginal value of
     probability" claim (`test_optimal_value_is_marginal_value`).
   - **dJ*/dC = ν*** (constrained MDP): already tested.
   - **dJ*/dr(s,a) = μ*(s,a)** and **dJ*/dp(s'|s,a) = γ μ*(s,a) v*(s')** hold only where μ*
     is unique (FD matches to 1e-10). At ties in q*, J* is convex and kinked in r: the
     one-sided derivatives differ (0 vs 0.06 in a constructed tie), so μ* is only a
     subgradient. These rows belong in the sequel, where regularization smooths them.
     (A p-perturbation test must keep p > 0: pushing entries of 3e-13 negative made one
     FD step wrong.)
   - **Not envelope applications:** actor–critic (the critic is not optimal; its error is
     the bias) and policy iteration (alternation, not differentiation of an optimum).

   Unlocks, for the sequel: inverse RL's gradient (with r = Φw, ∂J*/∂w = Φᵀμ* where μ* is
   unique: feature matching in apprenticeship learning and max-ent IRL), and the model row
   is the starting point for robust MDPs. In this post it would only tie "What Does the
   Multiplier Mean?", the LP section and the constrained-MDP paragraph together under
   multiplier-as-sensitivity.

8. **Reward shaping is a change of variables in λ** (SKIPPED by timv, 2026-12-15). With
   r' = r + γPΦ − Φ, the dual constraints for r' with λ are those for r with λ + Φ, so
   λ'* = v* − Φ and μ* is unchanged; every feasible μ's return shifts by the same −bᵀΦ.
   That is the policy invariance of potential-based shaping (Ng, Harada and Russell, 1999;
   check and link before citing). Pairs with "Where's the advantage?": how you write the
   problem moves the multipliers, not the solution.

9. **Regularized MDPs and convex conjugates** (MOVED to the sequel below by timv, 2026-12-15). Replace the hard max with the
   conjugate of a regularizer Ω (Geist, Scherrer and Pietquin, 2019; check before citing):
   hard max, soft max (log-sum-exp) and other regularizers become one family, and mirror
   descent methods (TRPO, MPO) become proximal steps on μ. Could become the frame for
   Generalizations instead of a list.

10. **Semirings** (another post). Evaluation is sum-product, optimal control max-product,
    entropy regularization interpolates; "policy iteration is Newton's method" (Gargiani et
    al.) is a case of semiring Newton, which connects to timv's semiring Newton work. Leave a
    pointer here at most.

## Possible sequel: regularized duality (2026-12-15)

A frame that ties together items 7 (envelope theorem) and 9 (regularized MDPs), mirror
descent, the entropy paragraph, the "p0 misses some states" aside and the PDHG difficulty.
Probably too much for this article; this one sets up the Lagrangian, a sequel shows what
regularization does to it. Nothing here is tested yet.

The unregularized LP is a degenerate case of convex duality:
- the map from multipliers to policy is an argmax (jumps, ties, not differentiable);
- the saddle function 𝓛(μ, λ) is bilinear, so neither strongly convex nor strongly concave,
  a structural reason the PDHG section has to work so hard;
- solutions can be non-unique (the p0 aside, ties between actions, randomization in
  constrained MDPs).

A strongly convex regularizer Ω on the policy (e.g., entropy) removes all three:
1. **Policy = gradient of the conjugate**, π = ∇Ω*(q_λ): for entropy, Ω* is log-sum-exp and
   its gradient is softmax. "Greedy" becomes a smooth, invertible map, and the soft Bellman
   equation is the dual optimality condition.
2. **Mirror descent is gradient ascent in dual coordinates.** For entropy, the dual
   coordinates are the logits; the proximal step log π_{k+1} = log π_k + η q_k adds up the
   q's, so KL-regularized iteration is entropy regularization with averaged q-values
   (Vieillard et al., 2020, "Leverage the Average"; check against the paper). Policy
   iteration (η → ∞), mirror descent and the natural gradient become steps in the dual
   geometry Ω defines. The one-knob view: the δ-weighted KL makes δ(s) cancel, extending "greedy
   steps don't care about scale" to mirror steps (exact for tabular softmax; approximate with
   function approximation).
3. **Strong convexity in the primal = smoothness in the dual**: unique solutions for every
   start distribution, a smooth dual objective, linear convergence of primal–dual methods.
4. **The envelope theorem without kinks.** Unregularized, J* is convex but kinked in r and
   p at ties in q*: dJ*/dr = μ* is only a subgradient there (dJ*/db = v* is always fine).
   With τ > 0, μ*_τ is unique and smooth, so dJ*_τ/dr = μ*_τ and dJ*_τ/dp = γμ*_τ v*_τ hold
   everywhere and the optimal policy itself is differentiable in the data, which is why
   max-ent IRL uses the entropy-regularized problem.
5. **τ → 0 recovers the LP**: the unregularized story is the limit, and its kinks are limits
   of smooth maps.

Possible extras (not core): mirror descent on μ (relative entropy policy search, TRPO;
Neu, Jonsson and Gómez, 2017), KL geometry on μ as a fix for PDHG (needs an experiment),
convergence rates (Lan, 2022; Xiao, 2022; Agarwal et al., 2021).

References to check before citing: Geist, Scherrer and Pietquin (2019); Neu, Jonsson and
Gómez (2017); Vieillard et al. (2020); Lan (2022); Xiao (2022); Agarwal et al. (2021).

Then the publication checklist (issue #8): review the glossary first, then publish.
