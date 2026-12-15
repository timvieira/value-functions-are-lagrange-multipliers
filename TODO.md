# To do

Story-level edits from the read-through on 2026-12-15, before publishing.
Items 1, 3 and 5 touch the article's claims, so each gets a draft for timv to approve first.

1. **"One Lagrangian" is overstated.** There are two: 𝓛(π, δ, λ) for the program and
   backprop (not convex), and 𝓛(μ, λ, η) for the linear program (convex). The intro says the
   results "come out of that one calculation", the Usual Story says they "all come from one
   Lagrangian", and the Algorithms intro says "the same Lagrangian", but saddle-point methods
   use the LP one. Fix: where the LP Lagrangian appears, say that μ = δπ carries one into the
   other and the balance multipliers λ are the same in both (that's why "value function" means
   the same thing in evaluation and in optimization). Soften "one Lagrangian" to "one idea".

2. **Saddle-point / PDHG section is the weakest link** (333 words of numerical tuning, and the
   tuned method still needs ~5,000 matrix–vector products to value iteration's ~200). Keep a
   short paragraph with the game view and Dai et al.; move the PDHG tuning into an aside or
   into `saddle_lp.py`.

3. **Link the two appearances of the advantage**: the baseline from rewriting the constraint
   ("Where's the advantage?") and the negated LP slack. One clause in the LP proposition.

4. **Generalizations is uneven.** Average reward, entropy and constrained MDPs are mechanical
   applications of the recipe; "Other dynamic programs" and the synthetic-gradients sentence
   are associative. Move synthetic gradients to Further Reading.

5. **Trim the intro by about a third** (433 words before the Usual Story). Keep the thesis and
   the four bullets.

6. **Move the Notation block** out of the middle of the first section (it interrupts just as
   the Lagrangian arrives): into the "vectors and matrices" paragraph, or a margin note.

## Abstractions that could unlock more (2026-12-15)

Proposed additions. Formulas checked by hand only: each needs a ✓ test, and timv's yes to
the exact equations, before it goes in.

7. **The envelope theorem** (recommended: the real unlock). The derivative of the optimal
   value with respect to any problem data is the partial derivative of the LP Lagrangian at
   the saddle point. One line each:
   - restart mass b(s): dJ*/db(s) = v*(s), the optimal value function;
   - reward r(s,a): dJ*/dr(s,a) = μ*(s,a), the optimal state–action frequencies;
   - transition p(s'|s,a): dJ*/dp(s'|s,a) = γ μ*(s,a) v*(s'), sensitivity to the model;
   - budget C (constrained MDP): dJ*/dC = ν*, already tested.

   Unlocks inverse RL's gradient (with r = Φw, dJ*/dw = Φᵀμ*: feature matching in
   apprenticeship learning and max-ent IRL), and the model row is the starting point for
   robust MDPs and model-based policy gradients. It would make multiplier-as-sensitivity the
   organizing idea, tying "What Does the Multiplier Mean?", the LP section and the
   constrained-MDP paragraph together. Could use the space freed by item 2.

8. **Reward shaping is a change of variables in λ** (recommended, small). With
   r' = r + γPΦ − Φ, the dual constraints for r' with λ are those for r with λ + Φ, so
   λ'* = v* − Φ and μ* is unchanged; every feasible μ's return shifts by the same −bᵀΦ.
   That is the policy invariance of potential-based shaping (Ng, Harada and Russell, 1999;
   check and link before citing). Pairs with "Where's the advantage?": how you write the
   problem moves the multipliers, not the solution.

9. **Regularized MDPs and convex conjugates** (larger). Replace the hard max with the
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
4. **The envelope theorem holds everywhere**, dJ*_τ/dr = μ*_τ with no kinks, which is why
   max-ent IRL uses the entropy-regularized problem.
5. **τ → 0 recovers the LP**: the unregularized story is the limit, and its kinks are limits
   of smooth maps.

Possible extras (not core): mirror descent on μ (relative entropy policy search, TRPO;
Neu, Jonsson and Gómez, 2017), KL geometry on μ as a fix for PDHG (needs an experiment),
convergence rates (Lan, 2022; Xiao, 2022; Agarwal et al., 2021).

References to check before citing: Geist, Scherrer and Pietquin (2019); Neu, Jonsson and
Gómez (2017); Vieillard et al. (2020); Lan (2022); Xiao (2022); Agarwal et al. (2021).

Then the publication checklist (issue #8): review the glossary first, then publish.
