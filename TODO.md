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

Then the publication checklist (issue #8): review the glossary first, then publish.
