title: Value Functions Are Not Just Expected Returns
date: 2026-12-11
status: draft
comments: true
tags: RL, Lagrange-multipliers, optimization, linear-programming, implicit-function-theorem, gradient

<macros>
\newcommand{\defeq}{\overset{\small\text{def}}{=}}
</macros>

<symbols>
\pi :: The policy: $\pi(a \mid s)$ is the probability of taking action $a$ in state $s$.
\pi^* :: An optimal policy, which maximizes $J_\pi$. It is greedy with respect to $q^*$.
\pi_\theta :: A parametric policy with parameters $\theta$, e.g., log-linear: $\pi_\theta(a \mid s) \propto \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(s,a)\big)$.
\theta :: The parameters of the policy $\pi_\theta$.
\boldsymbol{\theta} :: The parameters of the policy $\pi_\theta$.
\boldsymbol{\phi} :: The features of a state–action pair, $\boldsymbol{\phi}(s,a)$, used by a log-linear policy.
\gamma :: The discount factor, $0 \le \gamma < 1$.
p :: The transition probabilities: $p(s' \mid s,a)$ is the probability of moving to $s'$ after taking action $a$ in state $s$.
p_0 :: The initial-state distribution.
\mathbf{p}_0 :: The initial-state distribution, as a vector.
r :: The reward: $r(s,a)$ is the reward for taking action $a$ in state $s$.
\mathbf{b} :: The restart mass, $\mathbf{b} \defeq (1-\gamma)\, \mathbf{p}_0$: the right-hand side of the balance equations.
b :: The restart mass, $b(s) \defeq (1-\gamma)\, p_0(s)$: the right-hand side of the balance equations.
\mathbf{r}_\pi :: The policy's expected reward in each state, $r_\pi(s) \defeq \sum_a \pi(a \mid s)\, r(s,a)$.
r_\pi :: The policy's expected reward in state $s$, $r_\pi(s) \defeq \sum_a \pi(a \mid s)\, r(s,a)$.
\mathbf{P}_\pi :: The policy's state-to-state transition matrix, $P_\pi(s,s') \defeq \sum_a \pi(a \mid s)\, p(s' \mid s,a)$.
P_\pi :: The policy's state-to-state transition matrix, $P_\pi(s,s') \defeq \sum_a \pi(a \mid s)\, p(s' \mid s,a)$.
J_\pi :: The return of $\pi$: the normalized expected discounted reward, $J_\pi \defeq (1-\gamma)\, \mathbb{E}\left[ \sum_{t=0}^\infty \gamma^t \, r(s_t, a_t) \right] = \boldsymbol{\delta}_\pi^\top \mathbf{r}_\pi$.
J_{\pi_\theta} :: The return of the parametric policy $\pi_\theta$, a function of $\theta$.
J_{\pi^*} :: The return of an optimal policy, $J^*$.
J^* :: The optimal return, $J^* = \max_\pi J_\pi = \mathbf{b}^\top \mathbf{v}^*$.
J :: The objective of the constrained problem, $J(\pi, \boldsymbol{\delta}) \defeq \boldsymbol{\delta}^\top \mathbf{r}_\pi$, a function of the policy and a free vector $\boldsymbol{\delta}$.
\boldsymbol{\delta}_\pi :: The occupancy measure of $\pi$: the solution of the balance equations, $\boldsymbol{\delta}_\pi^\top = \mathbf{b}^\top + \gamma\, \boldsymbol{\delta}_\pi^\top \mathbf{P}_\pi$.
\delta_\pi :: The occupancy measure of $\pi$: the solution of the balance equations, $\delta_\pi(s') = b(s') + \gamma \sum_s \delta_\pi(s)\, P_\pi(s,s')$.
\boldsymbol{\delta}_{\pi^*} :: The occupancy measure of an optimal policy $\pi^*$.
\delta_{\pi^*} :: The occupancy measure of an optimal policy $\pi^*$.
\boldsymbol{\delta} :: A free vector of state masses, which the balance equations pin to $\boldsymbol{\delta}_\pi$.
\delta :: A free vector of state masses, which the balance equations pin to $\boldsymbol{\delta}_\pi$.
\mathcal{L} :: The Lagrangian, $\mathcal{L}(\pi, \boldsymbol{\delta}, \boldsymbol{\lambda}) \defeq \boldsymbol{\delta}^\top \mathbf{r}_\pi + \left( \mathbf{b}^\top + \gamma\, \boldsymbol{\delta}^\top \mathbf{P}_\pi - \boldsymbol{\delta}^\top \right) \boldsymbol{\lambda}$; for the linear program, $\mathcal{L}(\mu, \boldsymbol{\lambda}, \eta)$.
\boldsymbol{\lambda} :: The multipliers, one per balance equation. The backward pass sets them to $\mathbf{v}_\pi$.
\lambda :: The multipliers, one per balance equation. The backward pass sets them to $\mathbf{v}_\pi$.
\boldsymbol{\lambda}_\pi :: The solution of the backward pass for $\pi$, which is $\mathbf{v}_\pi$.
\boldsymbol{\lambda}^* :: The solution of the dual linear program, which is $\mathbf{v}^*$.
\boldsymbol{\lambda}_0 :: The critic's initial estimate of the multipliers.
\mathbf{v}_\pi :: The value function of $\pi$: the solution of the backward pass, $\mathbf{v}_\pi = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \mathbf{v}_\pi$.
v_\pi :: The value function of $\pi$: $v_\pi(s)$ is the expected discounted reward of following $\pi$ from state $s$.
\mathbf{v}_{\pi^*} :: The value function of an optimal policy, which is $\mathbf{v}^*$.
\mathbf{v}^* :: The optimal value function: the solution of the Bellman optimality equation, $v^*(s) = \max_a q^*(s,a)$.
v^* :: The optimal value function: the solution of the Bellman optimality equation, $v^*(s) = \max_a q^*(s,a)$.
\mathbf{v} :: A value-function iterate.
q_\pi :: The action value of $\pi$, $q_\pi(s,a) \defeq r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, v_\pi(s')$.
q^* :: The optimal action value: the action value $q_\pi$ of an optimal policy.
q_{\boldsymbol{\lambda}} :: The one-step lookahead, $q_{\boldsymbol{\lambda}}(s,a) \defeq r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, \lambda(s')$.
q_{\mathbf{v}_\pi} :: The one-step lookahead with $\boldsymbol{\lambda} = \mathbf{v}_\pi$, which is the action value $q_\pi$.
\hat{q} :: The critic's estimate of the action value, as used by the actor.
\mathbf{M}_\pi :: The successor representation, $\mathbf{M}_\pi \defeq (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}$.
M_\pi :: The successor representation, $\mathbf{M}_\pi \defeq (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}$: $M_\pi(s, s')$ is the expected discounted number of visits to $s'$ starting from $s$.
\boldsymbol{\Phi} :: A matrix of state features, one row per state.
\boldsymbol{\Psi}_\pi :: The successor features, $\boldsymbol{\Psi}_\pi = \mathbf{M}_\pi \boldsymbol{\Phi}$.
\mathbf{w} :: A vector of weights on features.
\mu :: The state–action frequencies, $\mu(s,a) \defeq \delta(s)\, \pi(a \mid s)$: the variables of the linear program.
\mu^* :: The optimal state–action frequencies, $\mu^*(s,a) = \delta_{\pi^*}(s)\, \pi^*(a \mid s)$.
\eta :: The multipliers on the nonnegativity constraints $\mu(s,a) \ge 0$; the slack $\eta(s,a) = \lambda(s) - q_{\boldsymbol{\lambda}}(s,a)$.
\eta^* :: The optimal slack, the negated optimal advantage: $\eta^*(s,a) = v^*(s) - q^*(s,a)$.
T :: The Bellman optimality operator: the right side of the Bellman optimality equation, with $\boldsymbol{\lambda}$ in place of $\mathbf{v}^*$.
\mathbf{e} :: The critic's expected temporal-difference error, $\mathbf{e} = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \boldsymbol{\lambda} - \boldsymbol{\lambda}$.
\mathbf{F}_\theta :: The Fisher information matrix of the policy, weighted by $\mu$.
\tau :: The temperature: the weight on the entropy regularizer.
g :: The multiplier on the normalization constraint $\sum_{s,a} \mu(s,a) = 1$ in the average-reward problem.
g^* :: The optimal average reward: the optimal multiplier on the normalization constraint.
h^* :: The optimal balance multipliers for the average-reward problem, which satisfy the average-reward Bellman equation.
</symbols>

<div style="background: #fff3cd; border-left: 4px solid #ffc107; padding: 12px 16px; margin-bottom: 1.5em; border-radius: 4px; font-size: 0.95em;"><p style="margin: 0;"><strong>Draft</strong> — This article is a work in progress. Content may change.</p></div>

The value function is usually introduced as an expected return: $v_\pi(s)$ is
the expected discounted reward of following the policy $\pi$ from state $s$.
That's a perfectly good definition, but there is another one that explains
quite a bit: the value function is a
[Lagrange multiplier](https://en.wikipedia.org/wiki/Lagrange_multiplier).
Write the return of a policy as a constrained optimization problem, whose
constraints say how probability flows between states. The value function is
the multiplier on those constraints, so $v_\pi(s)$ is the *marginal value* of
probability in state $s$: how much the return changes per extra unit of
probability that arrives there.

Several standard results come out of that one calculation:

* **[Value functions](#value-functions-by-the-method-of-lagrange-multipliers).**
  Policy evaluation is the backward pass of the program for the return, so
  backprop computes the value function, and the policy gradient theorem falls
  out in a few lines.

* **[Optimal value functions](#the-optimal-value-function-is-the-optimal-multiplier).**
  The optimal value function is the optimal multiplier: it solves the dual of
  a linear program over state–action frequencies, and the negated advantage is
  the slack in the dual's constraints.

* **[Algorithms](#algorithms-are-strategies-for-the-lagrangian).** Policy
  iteration, actor–critic and saddle-point methods are different strategies
  for the same Lagrangian. They differ in which of its conditions they solve
  exactly, and which they solve only approximately.

* **[Generalizations](#generalizations).** The same calculation covers average
  reward, entropy regularization and function approximation.

None of these facts is new on its own (the linear programming view goes back
to [Manne, 1960](https://doi.org/10.1287/mnsc.6.3.259)), but I don't often see them presented together, as
consequences of one idea. These connections have been in the back of my mind
for about a decade, and this post is where I finally work them all out. That
makes it longer than my usual posts, partly thanks to AI helpers, which made it
easy to chase down every loose end and to test every claim. The main thread
stands on its own, and the side trips are collapsed into asides, so feel free
to skip them.

**Before you start.** I assume you've seen Markov decision processes, policies,
value functions and the Bellman equation, and that you're comfortable with
gradients, the chain rule and solving linear systems. Some exposure to Lagrange
multipliers and LP duality helps. A
<a href="test_value_functions.py" class="verified" target="_blank">✓</a> marks
a claim that is numerically verified: click it to see its test in
[test_value_functions.py](https://github.com/timvieira/value-functions-are-lagrange-multipliers/blob/main/test_value_functions.py).

[TOC]


## The Usual Story

Take a Markov decision process with finitely many states and actions: an
initial-state distribution $p_0(s)$, transition probabilities $p(s' \mid s,
a)$, rewards $r(s,a)$, and a discount factor $0 \le \gamma < 1$. A policy
$\pi(a \mid s)$ picks actions, and we want the policy with the largest
(normalized<footnote>The factor $(1-\gamma)$ makes the weights
$(1-\gamma)\gamma^t$ sum to one, so $J_\pi$ is a weighted *average* of rewards, on
the same scale as $r$. It doesn't change which policy is best.</footnote>)
discounted return,

$$
J_\pi \defeq (1-\gamma)\, \mathbb{E}\left[ \sum_{t=0}^\infty \gamma^t \, r(s_t, a_t) \right]
$$

where $s_0 \sim p_0$, $a_t \sim \pi(\cdot \mid s_t)$, and $s_{t+1} \sim
p(\cdot \mid s_t, a_t)$.

The usual story introduces the value function $v_\pi(s)$ as the expected
return starting from state $s$, shows that it satisfies the Bellman equation,

$$
v_\pi(s) = \sum_a \pi(a \mid s) \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s, a) \, v_\pi(s') \right)
$$

and defines the **action value**

$$
q_\pi(s,a) \defeq r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, v_\pi(s')
$$

and the **advantage**, $q_\pi(s,a) - v_\pi(s)$.

Then come the theorems: the policy gradient theorem, policy improvement, the
linear programming formulation, ... each with its own proof and its own bag of
tricks. Here, they all come from one Lagrangian.


## Value Functions by the Method of Lagrange Multipliers

If we were writing *a program* to compute $J_\pi$, we wouldn't simulate
infinitely long trajectories. We'd compute how often the policy visits each
state, and average the rewards under that distribution. Vectors and matrices
make this compact: a bold lowercase letter is a vector with one entry per
state, and a bold uppercase letter is a matrix. For a fixed policy, collect
the expected reward in each state and the probability of moving from $s$ to
$s'$ in one step,

$$
\begin{align*}
r_\pi(s) &\defeq \sum_a \pi(a \mid s)\, r(s,a) \\
P_\pi(s, s') &\defeq \sum_a \pi(a \mid s)\, p(s' \mid s, a)
\end{align*}
$$

into the vector $\mathbf{r}_\pi$ and the matrix $\mathbf{P}_\pi$, and write the
**restart mass** $\mathbf{b} \defeq (1-\gamma)\, \mathbf{p}_0$. In code,

```python
b = (1-γ) * p0                                 # restart mass
I = np.eye(len(b))

def J(π):                                      # arrays π[s,a], r[s,a], p[s,a,s']
    r_π = np.einsum('sa,sa->s', π, r)          # expected reward in each state
    P_π = np.einsum('sa,sat->st', π, p)        # one-step transition matrix
    δ = np.linalg.solve(I - γ * P_π.T, b)      # how often each state is visited
    return δ @ r_π                             # the average reward under δ
```

This program is tested.<a href="test_value_functions.py#test_program_for_J" title="test_program_for_J" class="verified" target="_blank">✓</a>

In math, $J_\pi = \boldsymbol{\delta}_\pi^\top \mathbf{r}_\pi$, where
$\boldsymbol{\delta}_\pi$ is the unique solution to the **balance
equations**, written, as usual for distributions, with $\boldsymbol{\delta}_\pi$ as a
row vector that multiplies $\mathbf{P}_\pi$ from the left,<a href="test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility" class="verified" target="_blank">✓</a>

$$
\boldsymbol{\delta}_\pi^\top = \mathbf{b}^\top + \gamma\, \boldsymbol{\delta}_\pi^\top \mathbf{P}_\pi
$$

The vector $\boldsymbol{\delta}_\pi$ is called the (discounted) **occupancy
measure**. Read the balance equations one entry at a time,

$$
\delta_\pi(s') = b(s') + \gamma \sum_s \delta_\pi(s)\, P_\pi(s, s')
$$

and they say that the probability mass in state $s'$ either arrived by a
restart, $b(s') = (1-\gamma)\, p_0(s')$, or flowed in along a transition
(possibly from $s'$ itself). The restart is literal: $\boldsymbol{\delta}_\pi$ is
the stationary distribution of the process that, at every step, jumps to a
fresh state $s \sim p_0$ with probability $1-\gamma$, and otherwise follows
$\pi$ and $p$.<a href="test_value_functions.py#test_occupancy_is_restart_stationary" title="test_occupancy_is_restart_stationary" class="verified" target="_blank">✓</a><footnote>Equivalently,
$\delta_\pi(s) = (1-\gamma) \sum_{t=0}^\infty \gamma^t \Pr[s_t = s]$: a visit at time
$t$ counts $\gamma^t$, and the factor $(1-\gamma)$ makes the weights sum to
one.<a href="test_value_functions.py#test_occupancy_series" title="test_occupancy_series" class="verified" target="_blank">✓</a> Summing the balance equations over $s'$
gives the same normalization: the total mass $m = \sum_s \delta_\pi(s)$ satisfies
$m = (1-\gamma) + \gamma m$, so $m = 1$, and we never need to add a sum-to-one
constraint (but see the average-reward case
<a href="#vf-generalizations">below</a>). A related reading *ends* the episode
with probability $1-\gamma$ at each step, e.g., by moving to an absorbing state
with zero reward. Then $\delta_\pi(s)$ is $(1-\gamma)$ times the expected number of
visits to $s$ before the episode ends.<a href="test_value_functions.py#test_occupancy_absorbing_reading" title="test_occupancy_absorbing_reading" class="verified" target="_blank">✓</a> That is *not* the stationary
distribution of the chain with the absorbing state, which puts all its mass on
the absorbing state, so the restart version is the one to keep in
mind.</footnote>

Putting the two pieces together gives policy optimization as a constrained
optimization problem. Its objective is $J(\pi, \boldsymbol{\delta}) \defeq
\boldsymbol{\delta}^\top \mathbf{r}_\pi$, a function of the policy and of a
free vector $\boldsymbol{\delta}$ that the constraints pin to
$\boldsymbol{\delta}_\pi$; the policy enters through $\mathbf{r}_\pi$ and
$\mathbf{P}_\pi$.

$$
\begin{align*}
\underset{\pi}{\text{argmax}}\ & J(\pi, \boldsymbol{\delta}) \\
\text{s.t.} \quad
\boldsymbol{\delta}^\top &= \mathbf{b}^\top + \gamma\, \boldsymbol{\delta}^\top \mathbf{P}_\pi
\end{align*}
$$

The variables fall into three categories:

* **input variables** ($\pi$): the policy.

* **intermediate variables** ($\boldsymbol{\delta}$): defined by the balance
  equations. They are *cyclic* ($\delta(s')$ can depend on itself, through
  other states), so computing $\boldsymbol{\delta}$ takes a linear solve rather
  than a single sweep.

* **output variable** ($J$): the expected reward under $\boldsymbol{\delta}$ and $\pi$.

(We also need $\pi(\cdot \mid s)$ to be a distribution. I'll ignore that
constraint until the policy needs optimizing.)

**Notation.** The notation keeps the program's variables apart from the values
they take once the constraints are solved.

* Bare symbols are free variables of the program: $\pi$,
  $\boldsymbol{\delta}$, the multipliers $\boldsymbol{\lambda}$, and the
  objective $J(\pi, \boldsymbol{\delta})$.

* A subscript $\pi$ marks a quantity that the policy determines, either
  directly, like $\mathbf{r}_\pi$ and $\mathbf{P}_\pi$, or by solving the
  constraints, like $\boldsymbol{\delta}_\pi$ and the return $J_\pi =
  J(\pi, \boldsymbol{\delta}_\pi)$. A star marks the optimum, as in $\pi^*$
  and $J^*$.

* $\partial_{\boldsymbol{\lambda}} \mathcal{L}$ is short for the partial
  derivative $\partial \mathcal{L} / \partial \boldsymbol{\lambda}$, which
  holds the other free variables fixed.

### The Lagrangian

Attach a multiplier $\lambda(s')$ to each balance equation, i.e., a vector
$\boldsymbol{\lambda}$ of multipliers:

$$
\mathcal{L}(\pi, \boldsymbol{\delta}, \boldsymbol{\lambda})
\defeq \boldsymbol{\delta}^\top \mathbf{r}_\pi
+ \left( \mathbf{b}^\top + \gamma\, \boldsymbol{\delta}^\top \mathbf{P}_\pi - \boldsymbol{\delta}^\top \right) \boldsymbol{\lambda}
$$

Let's set the partial derivatives of $\mathcal{L}$ to zero, one variable type
at a time.<a href="test_value_functions.py#test_lagrangian_gradients" title="test_lagrangian_gradients, test_vector_form" class="verified" target="_blank">✓</a>

**Multipliers** ($\boldsymbol{\lambda}$): Setting the gradient with respect to the
multipliers to zero gives back the constraints,

$$
\begin{align*}
\partial_{\boldsymbol{\lambda}} \mathcal{L} = 0
\quad&\Leftrightarrow\quad
\boldsymbol{\delta}^\top = \mathbf{b}^\top + \gamma\, \boldsymbol{\delta}^\top \mathbf{P}_\pi \\
&\Leftrightarrow\quad
\boldsymbol{\delta}^\top = \mathbf{b}^\top (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}
\end{align*}
$$

So $\boldsymbol{\delta}$ must be the occupancy measure,
$\boldsymbol{\delta} = \boldsymbol{\delta}_\pi$.<a href="test_value_functions.py#test_forward_pass_is_occupancy" title="test_forward_pass_is_occupancy" class="verified" target="_blank">✓</a>
This is the **forward pass**: it computes the intermediate variables from the
inputs.

**Intermediate variables** ($\boldsymbol{\delta}$): Setting the gradient with
respect to the intermediate variables to zero tells us what to do with the
multipliers,

$$
\begin{align*}
\partial_{\boldsymbol{\delta}} \mathcal{L} = 0
\quad&\Leftrightarrow\quad
\boldsymbol{\lambda} = \mathbf{r}_\pi + \gamma\, \mathbf{P}_\pi \boldsymbol{\lambda} \\
&\Leftrightarrow\quad
\boldsymbol{\lambda} = (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}\, \mathbf{r}_\pi
\end{align*}
$$

Written out one entry at a time, the condition is

$$
\lambda(s) = \sum_a \pi(a \mid s) \left( r(s,a) + \gamma \sum_{s'} p(s' \mid s, a)\, \lambda(s') \right)
$$

*Key observation*: This equation should look very familiar. It is
*exactly* the Bellman equation! Its unique solution is $\boldsymbol{\lambda}_\pi =
\mathbf{v}_\pi$, the vector of values $v_\pi(s)$.<a href="test_value_functions.py#test_backward_pass_is_policy_evaluation" title="test_backward_pass_is_policy_evaluation" class="verified" target="_blank">✓</a>
Policy evaluation is the **backward pass**: it propagates credit from the rewards
back to the states that lead to them.

The expression in parentheses will keep coming back, so let's name it. For any
multipliers $\boldsymbol{\lambda}$, the **one-step lookahead** is

$$
q_{\boldsymbol{\lambda}}(s,a) \defeq r(s,a) + \gamma \sum_{s'} p(s' \mid s,a)\, \lambda(s')
$$

the reward for taking $a$ in $s$, plus the discounted multiplier of where it
lands. With it, the backward pass reads $\lambda(s) = \sum_a \pi(a \mid s)\,
q_{\boldsymbol{\lambda}}(s,a)$, and at its solution it is the action value,
$q_{\mathbf{v}_\pi} = q_\pi$.

Notice that both passes use the same matrix, from opposite sides. The forward
pass multiplies by $(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}$ from the left,
pushing probability mass forward along transitions, and the backward pass
multiplies by it from the right, pulling credit backward along the same
transitions. Both come from the one term that couples the two blocks,
$\gamma\, \boldsymbol{\delta}^\top \mathbf{P}_\pi \boldsymbol{\lambda}$. In
fact, the two passes are the two ways to group one product,

$$
J_\pi = \mathbf{b}^\top (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}\, \mathbf{r}_\pi
$$

Grouping the left pair first gives $\boldsymbol{\delta}_\pi^\top \mathbf{r}_\pi$
(forward), and grouping the right pair first gives $\mathbf{b}^\top
\mathbf{v}_\pi$ (backward).<a href="test_value_functions.py#test_vector_form" title="test_vector_form" class="verified" target="_blank">✓</a>
Note that $\mathbf{v}_\pi$ keeps its usual, unnormalized definition: the
$(1-\gamma)$ in $J_\pi$ lives in
$\mathbf{b}$.<a href="test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility" class="verified" target="_blank">✓</a>

Also notice what's missing: $\boldsymbol{\delta}$ dropped out. The Lagrangian is linear in
$\boldsymbol{\delta}$, so the multipliers don't depend on where the policy actually goes. We
can evaluate a policy in states that it never visits. That's why the value
function is a function of *every* state.

**Input variables** ($\pi$): Here's where it pays off. The policy enters
the Lagrangian only through $\mathbf{r}_\pi$ and $\mathbf{P}_\pi$, so its
gradient is

$$
\frac{\partial \mathcal{L}}{\partial \pi(a \mid s)}
= \delta(s)\, q_{\boldsymbol{\lambda}}(s,a)
$$

which, once the forward and backward passes have set $\boldsymbol{\delta} = \boldsymbol{\delta}_\pi$ and
$\boldsymbol{\lambda} = \mathbf{v}_\pi$, is $\delta_\pi(s)\, q_\pi(s,a)$. Better yet, at that point
it's also the derivative of the return, but a different *kind* of
derivative.<footnote>A partial derivative ($\partial$) nudges one variable and
holds the others fixed; a total derivative ($\mathrm{d}$) lets the variables
that the constraints tie to it follow along.
For more, see Wikipedia on
[total derivatives with indirect dependencies](https://en.wikipedia.org/wiki/Derivative_%28multivariable_calculus%29#Example:_Differentiation_with_indirect_dependencies).</footnote>
The policy moves the return *directly*, through $\mathbf{r}_\pi$ and
$\mathbf{P}_\pi$, and *indirectly*, through $\boldsymbol{\delta}_\pi$. The total
derivative $\mathrm{d}J_\pi/\mathrm{d}\pi$ counts both, while the partial
derivative $\partial\mathcal{L}/\partial\pi$ counts only the direct one. The
right multipliers make the indirect effect vanish.

<div class="theorem" markdown="1">

**Proposition (policy gradient theorem):** For any policy $\pi$,<a href="test_value_functions.py#test_policy_gradient_theorem" title="test_policy_gradient_theorem" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} J_\pi}{\mathrm{d} \pi(a \mid s)}
= \left. \frac{\partial \mathcal{L}}{\partial \pi(a \mid s)} \right|_{\boldsymbol{\delta} = \boldsymbol{\delta}_\pi,\ \boldsymbol{\lambda} = \mathbf{v}_\pi}
= \delta_\pi(s)\, q_\pi(s,a)
$$

<details class="derivation" markdown="1">
<summary>Proof</summary>

Since $\boldsymbol{\delta}_\pi$ satisfies the constraints, the second term of the Lagrangian
is zero, so $J_\pi = \mathcal{L}(\pi, \boldsymbol{\delta}_\pi, \boldsymbol{\lambda})$ for *any*
$\boldsymbol{\lambda}$.<a href="test_value_functions.py#test_return_is_lagrangian_for_any_multipliers" title="test_return_is_lagrangian_for_any_multipliers" class="verified" target="_blank">✓</a> Differentiate both sides with respect to $\pi$, remembering that
$\boldsymbol{\delta}_\pi$ depends on $\pi$ (by the
[implicit function theorem](https://en.wikipedia.org/wiki/Implicit_function_theorem),
because $\mathbf{I} - \gamma \mathbf{P}_\pi$ is invertible):<a href="test_value_functions.py#test_total_derivative_is_direct_plus_indirect" title="test_total_derivative_is_direct_plus_indirect" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} J_\pi}{\mathrm{d} \pi(a \mid s)}
= \frac{\partial \mathcal{L}}{\partial \pi(a \mid s)}
+ \sum_{s''} \frac{\partial \mathcal{L}}{\partial \delta(s'')}\, \frac{\mathrm{d} \delta_\pi(s'')}{\mathrm{d} \pi(a \mid s)}
$$

The second term is the indirect effect: it needs the derivative of the
occupancy measure with respect to the policy. But we get to choose
$\boldsymbol{\lambda}$, and choosing $\boldsymbol{\lambda} = \mathbf{v}_\pi$ makes
$\partial_{\boldsymbol{\delta}} \mathcal{L} = 0$, so the indirect effect vanishes.
What's left is the direct effect, the partial derivative that we already
computed, $\delta_\pi(s)\, q_\pi(s,a)$. <span class="qed">$\blacksquare$</span>

</details>

</div>

That's the whole proof. Compare it with the usual proof, which unrolls the
Bellman equation and pushes the derivative through an infinite sum. The
Lagrangian version says *why* $q_\pi$ shows up: it's assembled from the
multipliers of the constraints that the policy feeds into.

For a parameterized policy $\pi_\theta$, the chain rule turns this into the
usual [likelihood-ratio form](https://timvieira.github.io/blog/the-likelihood-ratio-gradient/),
$\mathbb{E}_{s \sim \delta_\pi,\, a \sim \pi}\big[ q_\pi(s,a)\, \mathrm{d} \log \pi_\theta(a \mid s) / \mathrm{d} \theta \big]$,<a href="test_value_functions.py#test_parameterized_policy_gradient" title="test_parameterized_policy_gradient" class="verified" target="_blank">✓</a>
and for a log-linear policy,
$\pi_\theta(a \mid s) \propto \exp\big(\boldsymbol{\theta}^\top \boldsymbol{\phi}(s,a)\big)$, it is
$\sum_{s,a} \delta_\pi(s)\, \pi(a \mid s) \left( q_\pi(s,a) - v_\pi(s) \right) \boldsymbol{\phi}(s,a)$.<a href="test_value_functions.py#test_softmax_policy_gradient" title="test_softmax_policy_gradient" class="verified" target="_blank">✓</a>

*Where's the advantage?* The constraint has more than one correct way to write
it. Since $\sum_a \pi(a \mid s) = 1$, we could have written its left-hand side
as $\sum_{a} \delta(s')\, \pi(a \mid s')$ instead of $\delta(s')$. That
Lagrangian has the same multipliers, but its gradient with respect to the
policy is $\delta_\pi(s) \left( q_\pi(s,a) - v_\pi(s) \right)$ instead of $\delta_\pi(s)\,
q_\pi(s,a)$.<a href="test_value_functions.py#test_equivalent_constraint_gives_advantage" title="test_equivalent_constraint_gives_advantage" class="verified" target="_blank">✓</a>
The two differ by $\delta_\pi(s)\, v_\pi(s)$, which is the same for every
action, so it's invisible to any change of the policy that keeps it a
distribution. In other words, the advantage form of the policy gradient, with its
baseline of $\mathbf{v}_\pi$, comes from a choice about how to write down the
constraint.

### What Does the Multiplier Mean?

The textbook interpretation of a Lagrange multiplier is a **sensitivity**: how
much the objective changes per unit change in the constraint's right-hand side.
Here, that right-hand side is $b(s)$, the probability mass that enters state
$s$ by restarting.

<div class="theorem" markdown="1">

**Proposition (the value function is the marginal value of probability, and backprop computes it):**
Treat the restart mass $\mathbf{b}$ as an input of the program for $J_\pi$,
alongside the policy $\pi$. Then<a href="test_value_functions.py#test_value_is_marginal_value" title="test_value_is_marginal_value, test_backprop_computes_value_function" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} J_\pi}{\mathrm{d} \mathbf{b}} = \mathbf{v}_\pi
$$

and reverse-mode automatic differentiation (backprop) of the program returns it
as the gradient for $\mathbf{b}$. The gradient that it returns for $\pi$ is the
policy gradient, $\delta_\pi(s)\, q_\pi(s,a)$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

$$
J_\pi = \boldsymbol{\delta}_\pi^\top \mathbf{r}_\pi
= \mathbf{b}^\top (\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1}\, \mathbf{r}_\pi
= \mathbf{b}^\top \mathbf{v}_\pi
$$

which is linear in $\mathbf{b}$ with gradient $\mathbf{v}_\pi$, since $\mathbf{v}_\pi$
doesn't depend on $\mathbf{b}$. Backprop gets the same answer one step at a time.
The program solves the balance equations,
$\boldsymbol{\delta}_\pi = \mathbf{A}^{-1} \mathbf{b}$ with
$\mathbf{A} = \mathbf{I} - \gamma \mathbf{P}_\pi^\top$, and returns
$J_\pi = \boldsymbol{\delta}_\pi^\top \mathbf{r}_\pi$. Backprop starts at the
output, where the adjoint of $\boldsymbol{\delta}_\pi$ is
$\partial J / \partial \boldsymbol{\delta} = \mathbf{r}_\pi$. The backward rule
for a linear solve $\mathbf{y} = \mathbf{A}^{-1} \mathbf{x}$ turns the adjoint
$\bar{\mathbf{y}}$ into $\bar{\mathbf{x}} = \mathbf{A}^{-\top} \bar{\mathbf{y}}$, so
the adjoint of $\mathbf{b}$ is
$(\mathbf{I} - \gamma \mathbf{P}_\pi)^{-1} \mathbf{r}_\pi = \mathbf{v}_\pi$.
Backprop returns total derivatives, so the gradient for $\pi$ is
$\mathrm{d} J_\pi / \mathrm{d} \pi(a \mid s)$, which the policy gradient theorem
evaluates. <span class="qed">$\blacksquare$</span>

</details>

</div>

So $v_\pi(s)$ is how much the return changes if a little extra probability mass
shows up in state $s$. That's precisely the informal meaning of "the value of
being in state $s$," but now it's a *derivative*, not a definition. It's a
total derivative, because the extra mass flows on through
$\boldsymbol{\delta}_\pi$ to every state that $s$ can reach: in automatic
differentiation terms, $\mathbf{v}_\pi$ is the adjoint of $\mathbf{b}$. And it
means we can compute the value function without ever writing down a Bellman
equation: differentiate the program for $J_\pi$.

<details class="derivation" markdown="1">
<summary>In code</summary>

The same program as before, in PyTorch, with `r`, `p`, `γ` and `I` as tensors:

```python
def J(π, b):                                   # the program for J, in torch
    r_π = torch.einsum('sa,sa->s', π, r)
    P_π = torch.einsum('sa,sat->st', π, p)
    δ = torch.linalg.solve(I - γ * P_π.T, b)
    return δ @ r_π

J(π, b).backward()                             # backprop
assert np.allclose(b.grad, v_π)                # the value function
assert np.allclose(π.grad, δ_π[:, None] * q_π) # the policy gradient
```

</details>

The backward pass through the linear solve *is* policy evaluation: it solves
the same system as the forward pass, with the transposed matrix. That's the
backward pass from the Lagrangian, now carried out by an autodiff library that
knows nothing about MDPs.

Both passes share one matrix, and it has a name of its own. $\mathbf{M}_\pi \defeq (\mathbf{I} -
\gamma \mathbf{P}_\pi)^{-1} = \sum_{t=0}^\infty \gamma^t \mathbf{P}_\pi^t$ is
the **successor representation** ([Dayan, 1993](https://doi.org/10.1162/neco.1993.5.4.613)): $M_\pi(s, s')$ is the expected
discounted number of visits to $s'$ starting from $s$. Each row of
$\mathbf{M}_\pi$, times $1-\gamma$, is the occupancy measure of a run that
starts in that row's state, and $\boldsymbol{\delta}_\pi^\top = \mathbf{b}^\top
\mathbf{M}_\pi$ mixes the rows by the start distribution. Each column says how
much the values depend on the reward in that column's state, $\mathbf{v}_\pi =
\mathbf{M}_\pi \mathbf{r}_\pi$. Its entries are derivatives of both passes,

$$
M_\pi(s, s') = \frac{\mathrm{d}\delta_\pi(s')}{\mathrm{d}b(s)} = \frac{\mathrm{d}v_\pi(s)}{\mathrm{d}r_\pi(s')}
$$

so the forward and backward passes are two readings of one table. If the
rewards are linear in features, $\mathbf{r}_\pi = \boldsymbol{\Phi}
\mathbf{w}$, then $\mathbf{v}_\pi = \boldsymbol{\Psi}_\pi \mathbf{w}$, where
$\boldsymbol{\Psi}_\pi = \mathbf{M}_\pi \boldsymbol{\Phi}$ are the *successor
features* of [Barreto et al. (2017)](https://arxiv.org/abs/1606.05312), who put the features on transitions
$(s, a, s')$ rather than states.<a href="test_value_functions.py#test_successor_representation" title="test_successor_representation" class="verified" target="_blank">✓</a>


## The Optimal Value Function Is the Optimal Multiplier

So far, the policy has been fixed. What about optimizing it? Let's put $\pi$
back in as a decision variable, along with its constraints, $\pi(a \mid s) \ge
0$ and $\sum_a \pi(a \mid s) = 1$. As written, the problem is not convex: the
constraints multiply $\boldsymbol{\delta}$ by $\pi$. But there's a classic trick
([Manne, 1960](https://doi.org/10.1287/mnsc.6.3.259)). Change variables to the joint state–action frequencies,
$\mu(s,a) \defeq \delta(s)\, \pi(a \mid s)$. Everything becomes linear:

$$
\begin{align*}
\underset{\mu \ge 0}{\text{max}}\ & \sum_{s,a} \mu(s,a)\, r(s,a) \\
\text{s.t.} \quad
\sum_a \mu(s',a) &= b(s') + \gamma \sum_{s,a} \mu(s,a)\, p(s' \mid s, a) \\
& \qquad \forall s'
\end{align*}
$$

We can recover the original variables from a solution:
$\delta(s) = \sum_a \mu(s,a)$ and $\pi(a \mid s) = \mu(s,a)/\delta(s).$
The sum-to-one constraint on $\pi$ is automatic.

The Lagrangian now has two kinds of multipliers: $\lambda(s')$ for the balance
equations, as before, and $\eta(s,a) \ge 0$ for the nonnegativity constraints,

$$
\begin{align*}
& \mathcal{L}(\mu, \boldsymbol{\lambda}, \eta) \defeq \sum_{s,a} \mu(s,a)\, r(s,a) \\
& \quad + \sum_{s'} \lambda(s') \Big( b(s') + \gamma \sum_{s,a} \mu(s,a)\, p(s' \mid s, a) \\
& \qquad\qquad - \sum_a \mu(s',a) \Big) \\
& \quad + \sum_{s,a} \eta(s,a)\, \mu(s,a)
\end{align*}
$$

Setting $\partial_{\mu(s,a)} \mathcal{L} = 0$ and solving for the slack gives

$$
\eta(s,a) = \lambda(s) - q_{\boldsymbol{\lambda}}(s,a)
$$

The requirement that $\eta \ge 0$ turns this into a family of inequalities,
which are precisely the constraints of the dual linear program,

$$
\begin{align*}
\underset{\boldsymbol{\lambda}}{\text{min}}\ & \sum_{s} b(s)\, \lambda(s) \\
\text{s.t.} \quad
\lambda(s) &\ge q_{\boldsymbol{\lambda}}(s,a) \quad \forall s, a
\end{align*}
$$

Here's the punchline.

<div class="theorem" markdown="1">

**Proposition:** Suppose $p_0(s) > 0$ for every state. Then the dual linear
program has the unique solution $\boldsymbol{\lambda}^* = \mathbf{v}^*$, the optimal value
function.<a href="test_value_functions.py#test_lp_multipliers_are_optimal_values" title="test_lp_multipliers_are_optimal_values" class="verified" target="_blank">✓</a> Moreover, at the optimum,

* the slack is the negated optimal advantage, $\eta^*(s,a) = v^*(s) - q^*(s,a) \ge 0$;
* complementary slackness, $\mu^*(s,a)\, \eta^*(s,a) = 0$, says that an
  optimal policy only takes actions with zero advantage, i.e., it is greedy
  with respect to $q^*$, and then the constraints that hold with equality give
  the Bellman optimality equation, $v^*(s) = \max_a q^*(s,a)$;
* there is no duality gap: $J^* = J_{\pi^*} = \sum_s b(s)\, v^*(s)$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

The proof needs one fact from dynamic programming: the Bellman optimality
equation, $v^*(s) = \max_a q^*(s,a)$, has a unique solution $\mathbf{v}^*$, and a
policy $\pi^*$ that is greedy with respect to $q^*$ has $\mathbf{v}_{\pi^*} =
\mathbf{v}^*$ ([Puterman, 1994](https://doi.org/10.1002/9780470316887), Chapter 6). The rest is linear
programming duality.<a href="test_value_functions.py#test_lp_duality_proof" title="test_lp_duality_proof" class="verified" target="_blank">✓</a>

*Dual feasibility.* $v^*(s) = \max_a q^*(s,a) \ge q^*(s,a)$ for every $s$ and
$a$, so $\boldsymbol{\lambda} = \mathbf{v}^*$ satisfies every dual constraint, with
slack $\eta^*(s,a) = v^*(s) - q^*(s,a) \ge 0$.

*No duality gap.* $\mu^*(s,a) = \delta_{\pi^*}(s)\, \pi^*(a \mid s)$ is primal
feasible, because $\boldsymbol{\delta}_{\pi^*}$ satisfies the balance equations (the
forward pass). Its objective is $J_{\pi^*} = \mathbf{b}^\top \mathbf{v}_{\pi^*} =
\mathbf{b}^\top \mathbf{v}^*$, which is the dual objective at $\mathbf{v}^*$. By weak
duality, every primal objective is at most every dual objective, so both are
optimal and there is no gap.

*Uniqueness.* Complementary slackness holds between any primal optimum and any
dual optimum. Since $\boldsymbol{\delta}_{\pi^*} \ge \mathbf{b} > 0$, $\mu^*$ is positive
on the action that $\pi^*$ takes in every state, so any dual optimum
$\boldsymbol{\lambda}$ satisfies that action's constraint with equality:
$\boldsymbol{\lambda} = \mathbf{r}_{\pi^*} + \gamma \mathbf{P}_{\pi^*} \boldsymbol{\lambda}$. That's the
backward pass for $\pi^*$, and its unique solution is $\mathbf{v}_{\pi^*} =
\mathbf{v}^*$.

The remaining claims are the KKT conditions:<a href="test_value_functions.py#test_kkt_at_optimum" title="test_kkt_at_optimum" class="verified" target="_blank">✓</a>
stationarity gave us $\eta^*(s,a) = v^*(s) - q^*(s,a)$, and complementary slackness says that
$\mu^*(s,a) > 0$ only where $q^*(s,a) = v^*(s)$.
<span class="qed">$\blacksquare$</span>

</details>

</div>

<details class="derivation" markdown="1">
<summary>Aside: what if p<sub>0</sub> misses some states?</summary>

If some states have $p_0(s) = 0$, the optimal value function is still unique,
and it still solves the dual program, but the dual program can have other
solutions. The uniqueness step pins $\boldsymbol{\lambda}$ down only where
$\delta_{\pi^*}(s) > 0$: every dual optimum equals $\mathbf{v}^*$ on the states that
$p_0$ reaches by taking optimal actions, and elsewhere it can be anything
feasible.<a href="test_value_functions.py#test_dual_lp_without_full_support" title="test_dual_lp_without_full_support" class="verified" target="_blank">✓</a><footnote>Why doesn't the
dual's solution depend on $\mathbf{b}$? The dual constraints say $\boldsymbol{\lambda} \ge
T\boldsymbol{\lambda}$, where $T$ is the Bellman optimality operator: the right
side of the Bellman optimality equation, with $\boldsymbol{\lambda}$ in place of
$\mathbf{v}^*$. $T$ is monotone and a $\gamma$-contraction with fixed point
$\mathbf{v}^*$, so every feasible $\boldsymbol{\lambda}$ satisfies $\boldsymbol{\lambda} \ge
T\boldsymbol{\lambda} \ge T^2\boldsymbol{\lambda} \ge \cdots \to \mathbf{v}^*$. So $\mathbf{v}^*$ is
the least element of the dual feasible set, every $\mathbf{b} > 0$ picks it out,
and the same policy is optimal from every start
distribution.<a href="test_value_functions.py#test_least_element" title="test_least_element" class="verified" target="_blank">✓</a></footnote>

</details>

**A picture.** With two states, every candidate value function is a point in
the plane, so we can see both programs at once. The figure below uses a
two-state, two-action MDP from [Dadashi et al. (2019)](https://arxiv.org/abs/1901.11524). The gray region is the
**value polytope**: the set of $\mathbf{v}_\pi$ over all stochastic policies $\pi$.
The blue region is the dual feasible set: the multipliers $\boldsymbol{\lambda}$ that satisfy every dual constraint.
Each of the four lines is one dual constraint, labeled by its state-action
pair.

The two regions touch at exactly one point, the star, $\mathbf{v}^*$. Every value
function is below it and every feasible multiplier is above it, which is weak
duality in coordinates: $J_\pi = \mathbf{b}^\top \mathbf{v}_\pi \le \mathbf{b}^\top \mathbf{v}^* \le \mathbf{b}^\top
\boldsymbol{\lambda}$.<a href="test_value_functions.py#test_value_polytope_and_dual_region" title="test_value_polytope_and_dual_region" class="verified" target="_blank">✓</a>
The dotted line is the level set $\mathbf{b}^\top \boldsymbol{\lambda} = J^*$: it supports both
regions at $\mathbf{v}^*$, and that is strong duality. The two regions also share their
walls. Dadashi et al. showed that policies that agree in every state but one
trace out a line segment. In fact, a policy that always plays $a$ in state $s$
has its value function on the line where the dual constraint for $(s, a)$
holds with equality: the constraint is tight because $v_\pi(s) = q_\pi(s,a)$.
At $\mathbf{v}^*$, the tight lines are the actions the optimal policy takes and the
loose ones have slack $\eta^*(s,a) = v^*(s) - q^*(s,a) > 0$, which is complementary slackness.

Hover over (or tap) a line to see its constraint and its edge of the polytope.
Move the sliders to change the policy, drag the diamond to move $\boldsymbol{\lambda}$
around, or run policy iteration, which hops between corners of the polytope
until it reaches $\mathbf{v}^*$.

<div id="vf-polytope"><img src="../figures/value-functions-polytope.png" alt="The value polytope and the dual feasible region of a two-state MDP" style="max-width:100%"></div>
<script src="../figures/polytope.js"></script>

<details class="derivation" markdown="1">
<summary>Aside: why isn't the value polytope convex?</summary>

In the figure, the gray region is not
convex, and Dadashi et al. note that value polytopes generally aren't. The
one-step lookahead explains why: it says which multipliers are value functions.

<div class="theorem" markdown="1">

**Proposition:** $\boldsymbol{\lambda} = \mathbf{v}_\pi$ for some policy $\pi$ if and only if,
for every state $s$,<a href="test_value_functions.py#test_value_polytope_is_not_convex" title="test_value_polytope_is_not_convex" class="verified" target="_blank">✓</a>
$$
\min_a q_{\boldsymbol{\lambda}}(s,a) \le \lambda(s) \le \max_a q_{\boldsymbol{\lambda}}(s,a).
$$

<details class="derivation" markdown="1">
<summary>Proof</summary>

If $\boldsymbol{\lambda} = \mathbf{v}_\pi$, the backward pass says
$\lambda(s) = \sum_a \pi(a \mid s)\, q_{\boldsymbol{\lambda}}(s,a)$, an average of $q_{\boldsymbol{\lambda}}(s, \cdot)$,
so it lies between the smallest and the largest. Conversely, if $\lambda(s)$ lies between
them, some mixture $\pi(\cdot \mid s)$ of the worst and the best action has
$\sum_a \pi(a \mid s)\, q_{\boldsymbol{\lambda}}(s,a) = \lambda(s)$. Doing this in every state gives
$\boldsymbol{\lambda} = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi \boldsymbol{\lambda}$, whose only solution is
$\mathbf{v}_\pi$. <span class="qed">$\blacksquare$</span>

</details>

</div>

Compare this with dual feasibility, $\lambda(s) \ge q_{\boldsymbol{\lambda}}(s,a)$ for
*every* action. Each constraint is a half-space, and the dual feasible set is their
intersection, so it is convex. The polytope's upper bound,
$\lambda(s) \le \max_a q_{\boldsymbol{\lambda}}(s,a)$, asks only that $\lambda(s) \le q_{\boldsymbol{\lambda}}(s,a)$
for *some* action, which is a union of half-spaces, and a union of half-spaces
needn't be convex. The lower bound is a union too. The two sets meet where
$\lambda(s) = \max_a q_{\boldsymbol{\lambda}}(s,a)$ in every state, which is the Bellman optimality
equation, so they meet only at $\mathbf{v}^*$.

Isn't non-convexity what Manne's trick was for? It is, but only for one start
distribution. For a fixed $\mathbf{b}$, the occupancy measures $\mu$ form a convex
polytope (the linear program's feasible set), so the returns
$J_\pi = \mathbf{b}^\top \mathbf{v}_\pi$, its image under a linear map, form an interval. The
vector $\mathbf{v}_\pi$ asks for more: $v_\pi(s)$ is the return from starting in $s$,
so it needs an occupancy measure for each start state, all with the same policy.
Averaging the occupancy measures of two policies $\pi_1$ and $\pi_2$ gives the
occupancy measure of the policy $\pi(a \mid s') = \mu(s',a)/\delta(s')$, which mixes
$\pi_1$ and $\pi_2$ in state $s'$ with weights $\delta_{\pi_1}(s')$ and
$\delta_{\pi_2}(s')$. Those weights depend on where you start, so the averages for
different start states are generally different policies, and no single policy has the
averaged values.<a href="test_value_functions.py#test_value_polytope_is_not_convex" title="test_value_polytope_is_not_convex" class="verified" target="_blank">✓</a>

</details>

So, the optimal value function is not just the expected return of the optimal
policy. It's the multiplier on the balance constraints: the marginal value of
probability in each state. The Bellman
optimality equation is not just a recursive identity. It's dual feasibility
plus complementary slackness.


## Algorithms Are Strategies for the Lagrangian

The stationarity conditions of the Lagrangian say what each block of variables
must satisfy at the optimum. An algorithm is a strategy for getting there:
which conditions it solves exactly, which it solves only approximately, and in
what order. Policy iteration solves each block exactly in turn, actor–critic
methods solve the backward pass inexactly, and saddle-point methods move all
the blocks at once.

### Policy Iteration Is Block-Coordinate Ascent

Policy iteration takes block-coordinate steps that solve exactly for the
intermediate variables, then for the multipliers, and then for the policy:

1. Solve $\partial_{\boldsymbol{\lambda}} \mathcal{L} = 0$ for $\boldsymbol{\delta}$: $\boldsymbol{\delta} = \boldsymbol{\delta}_\pi$.
2. Solve $\partial_{\boldsymbol{\delta}} \mathcal{L} = 0$ for $\boldsymbol{\lambda}$: $\boldsymbol{\lambda} = \mathbf{v}_\pi$ (policy evaluation).
3. Maximize $\mathcal{L}$ over policies with $\boldsymbol{\delta}$ and $\boldsymbol{\lambda}$ held fixed.
   $\mathcal{L}$ is linear in $\pi(\cdot \mid s)$ with coefficients
   $\delta(s)\, q_\pi(s,a)$, so the maximizer puts all its mass on $\arg\max_a
   q_\pi(s,a)$ (policy improvement).

Notice that $\delta(s) \ge 0$ doesn't change which action wins step 3, so
policy iteration can skip step 1 entirely. That's why you never see occupancy
measures in policy iteration: they're there, but their only job is to scale
the gradient, and greedy steps don't care about scale. The steps reach the
optimum of the linear program, and $J_\pi$ never decreases along the way (that's
the policy improvement theorem).<a href="test_value_functions.py#test_policy_iteration_is_block_coordinate" title="test_policy_iteration_is_block_coordinate" class="verified" target="_blank">✓</a>

### Actor–Critic Methods Solve the Backward Pass Inexactly

Policy *gradient* methods make the same two solves, then take a gradient step
on the policy instead of maximizing. Actor–critic methods relax the second
solve. A **critic** keeps an estimate $\boldsymbol{\lambda}$ of the multipliers
and improves it incrementally (e.g., by temporal-difference learning), and an
**actor** steps along the partial derivative, with the critic's one-step lookahead
in place of $q_\pi$,

$$
\frac{\partial \mathcal{L}}{\partial \pi(a \mid s)} = \delta_\pi(s)\, q_{\boldsymbol{\lambda}}(s,a)
$$

How wrong is this step when the critic is wrong? The total derivative already
told us: the error is the indirect effect, and its coefficient is
$\partial_{\boldsymbol{\delta}} \mathcal{L} = \mathbf{r}_\pi + \gamma \mathbf{P}_\pi
\boldsymbol{\lambda} - \boldsymbol{\lambda}$, which is the critic's **expected
temporal-difference error**. Call it $\mathbf{e}$.

<div class="theorem" markdown="1">

**Proposition (critic bias):** For any policy $\pi$ and any multipliers
$\boldsymbol{\lambda}$,<a href="test_value_functions.py#test_actor_critic_bias" title="test_actor_critic_bias" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} J_\pi}{\mathrm{d} \pi(a \mid s)} - \delta_\pi(s)\, q_{\boldsymbol{\lambda}}(s,a)
= \gamma\, \delta_\pi(s) \sum_{s'} p(s' \mid s,a)\, (\mathbf{M}_\pi \mathbf{e})(s')
$$

where $\mathbf{M}_\pi \mathbf{e} = \mathbf{v}_\pi - \boldsymbol{\lambda}$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

$\mathbf{M}_\pi \mathbf{e} = \mathbf{M}_\pi \big(\mathbf{r}_\pi - (\mathbf{I} -
\gamma \mathbf{P}_\pi) \boldsymbol{\lambda}\big) = \mathbf{v}_\pi -
\boldsymbol{\lambda}$. By the policy gradient theorem, the left side is
$\delta_\pi(s) \big(q_\pi(s,a) - q_{\boldsymbol{\lambda}}(s,a)\big)$, and
$q_\pi(s,a) - q_{\boldsymbol{\lambda}}(s,a) = \gamma \sum_{s'} p(s' \mid s,a)
\big(v_\pi(s') - \lambda(s')\big)$.
<span class="qed">$\blacksquare$</span>

</details>

</div>

The critic's temporal-difference errors reach the actor through the successor
representation, so an error in one state biases the policy in every state that
leads to it. The bias vanishes exactly when the critic has solved the backward
pass, $\mathbf{e} = \mathbf{0}$.

**Two timescales.** This is why actor–critic methods run the critic on a faster
timescale than the actor ([Konda and Tsitsiklis, 2000](https://papers.nips.cc/paper_files/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)).
At $\boldsymbol{\delta} = \boldsymbol{\delta}_\pi$, the constraint term is zero,
so $\mathcal{L}$ doesn't depend on $\boldsymbol{\lambda}$ at all. The critic
isn't optimizing anything; it's solving the stationarity condition
$\partial_{\boldsymbol{\delta}} \mathcal{L} = 0$, and the actor's step is the
gradient of $J_\pi$ only once that holds. A slow actor sees a critic that has
nearly caught up with the current policy. Each exact sweep of the backward
pass, $\boldsymbol{\lambda} \leftarrow \mathbf{r}_\pi + \gamma \mathbf{P}_\pi
\boldsymbol{\lambda}$, shrinks $\mathbf{v}_\pi - \boldsymbol{\lambda}$ by a
factor of $\gamma$ (in the max norm), so after $K$ sweeps from
$\boldsymbol{\lambda}_0$ the bias is at most $\gamma^{K+1}\, \delta_\pi(s)\,
\lVert \mathbf{v}_\pi - \boldsymbol{\lambda}_0 \rVert_\infty$.<a href="test_value_functions.py#test_critic_sweeps" title="test_critic_sweeps" class="verified" target="_blank">✓</a>
Policy iteration is the limit $K = \infty$, with a greedy step for the actor.
This is a different algorithm from the saddle-point methods in
[Saddle-Point Methods for the Linear Program](#saddle-point-methods-for-the-linear-program), where the
critic plays against the actor on the linear program; here it solves an
equation for it.

<details class="derivation" markdown="1">
<summary>Aside: which critic errors matter?</summary>

With a parameterized policy $\pi_\theta$, the
actor uses the critic's $\hat{q}$ only through

$$
\sum_{s,a} \mu(s,a)\, \hat{q}(s,a)\, \frac{\mathrm{d} \log \pi_\theta(a \mid s)}{\mathrm{d} \theta},
\qquad \mu(s,a) \defeq \delta_\pi(s)\, \pi_\theta(a \mid s)
$$

an inner product of $\hat{q}$ with the score features $\mathrm{d} \log
\pi_\theta(a \mid s) / \mathrm{d}\theta$, weighted by the occupancy measure.
Any error $q_\pi - \hat{q}$ that is orthogonal to the scores under that
weighting is invisible to the actor. This is the parameterized version of the
*Where's the advantage?* paragraph above, where an error that was the same for
every action was invisible. So the critic only needs the projection of
$q_\pi$ onto the scores, and a critic built from the scores themselves,
$\hat{q} = \mathbf{w}^\top \mathrm{d} \log \pi_\theta / \mathrm{d}\theta$, fit to
$q_\pi$ by least squares weighted by $\mu$, gives the exact gradient even though
$\hat{q} \ne q_\pi$.<a href="test_value_functions.py#test_compatible_critic" title="test_compatible_critic" class="verified" target="_blank">✓</a> These are the **compatible features** of
[Sutton et al. (2000)](https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html),
and Konda and Tsitsiklis build their critics on this projection. Notice the
weighting: the critic's regression is weighted by the primal variable
$\boldsymbol{\delta}_\pi$.

The critic's weights are useful in their own right. The least-squares
conditions say $\mathbf{F}_\theta\, \mathbf{w} = \mathrm{d}J_{\pi_\theta}/\mathrm{d}\theta$, where
$\mathbf{F}_\theta \defeq \sum_{s,a} \mu(s,a)\, \frac{\mathrm{d} \log \pi_\theta(a \mid s)}{\mathrm{d}\theta} \frac{\mathrm{d} \log \pi_\theta(a \mid s)}{\mathrm{d}\theta}^{\!\top}$
is the policy's Fisher information. So
$\mathbf{w} = \mathbf{F}_\theta^{-1}\, \mathrm{d}J_{\pi_\theta}/\mathrm{d}\theta$ is the
**natural gradient**, and an actor that steps along $\mathbf{w}$ gets it for
free, without forming $\mathbf{F}_\theta$
([Kakade, 2002](https://papers.nips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html)).<a href="test_value_functions.py#test_compatible_critic_weights_are_natural_gradient" title="test_compatible_critic_weights_are_natural_gradient" class="verified" target="_blank">✓</a>

</details>

### Saddle-Point Methods for the Linear Program

Nothing forces us to use the block-coordinate strategy. The
Lagrangian of the linear program is a saddle-point problem,
$\max_{\mu \ge 0} \min_{\boldsymbol{\lambda}} \mathcal{L}(\mu, \boldsymbol{\lambda})$, and we can attack it
with any saddle-point method, e.g., gradient descent–ascent, extragradient, or
ADMM. This gives a game-theoretic view of actor–critic methods, in which a
"weighted actor" $\mu$ plays against a "dual critic" $\boldsymbol{\lambda}$, with no
separate policy-evaluation phase. Dai et al.
([2018a](https://arxiv.org/abs/1712.10282), [2018b](https://arxiv.org/abs/1712.10285))
develop algorithms along these lines, and
[Nachum and Dai (2020)](https://arxiv.org/abs/2001.01866) survey the broader
family of duality-based methods for RL.

A word of caution: the naive versions of these saddle-point methods that I
tried converged far more slowly than policy iteration on small tabular
problems. The fix comes from the linear programming literature, which is the
point of this whole post: once a problem has an optimization form, its toolbox
comes for free. Use the primal–dual hybrid gradient method (PDHG;
[Chambolle and Pock, 2011](https://doi.org/10.1007/s10851-010-0251-1)). It is
gradient descent–ascent with one change: the step on $\boldsymbol{\lambda}$ is
taken at an extrapolated primal point, one step further along $\mu$'s last
move. Give it a step size tied to the norm of the constraint matrix. Restart it from its
running average, which gives linear convergence on linear programs
([Applegate et al., 2023](https://doi.org/10.1007/s10107-022-01901-9)). Add a
**primal weight** that balances the primal and dual step sizes
([Applegate et al., 2021](https://arxiv.org/abs/2106.04756)), here
$1/(1-\gamma)$. That choice makes sense: $\mathbf{v}^*$ has entries of size
$\lVert r \rVert/(1-\gamma)$, while the primal variables sum to one,
$\sum_{s,a} \mu(s,a) = 1$. On a random 50-state MDP, these changes take the method from no
progress in 40,000 matrix–vector products to $\lVert \mathbf{v} - \mathbf{v}^*
\rVert_\infty < 10^{-8}$ in about 5,000.<a href="test_value_functions.py#test_restarted_pdhg" title="test_restarted_pdhg" class="verified" target="_blank">✓</a> Value iteration needs
about 200. (The naive and improved solvers are side by side in
[saddle_lp.py](https://github.com/timvieira/value-functions-are-lagrange-multipliers/blob/main/saddle_lp.py).) Value iteration
exploits a contraction that a generic LP method knows nothing
about, and exact policy evaluation is a really good block-coordinate step when
you can afford it. The interesting cases are the ones where you can't.


<div id="vf-generalizations"></div>
## Generalizations

**Average reward.** For the average reward criterion, drop $\gamma$ and $\mathbf{b}$
from the balance equations. Now the balance equations no longer pin down the
total mass, so we have to add the constraint $\sum_{s,a} \mu(s,a) = 1$, and it
gets its own multiplier, $g$. At the optimum, $g^*$ is the optimal average
reward, and the balance multipliers $h^*$ satisfy the average-reward Bellman
equation,<a href="test_value_functions.py#test_average_reward_multiplier_is_gain" title="test_average_reward_multiplier_is_gain" class="verified" target="_blank">✓</a>

$$
g^* + h^*(s) = \max_a \left( r(s,a) + \sum_{s'} p(s' \mid s,a)\, h^*(s') \right)
$$

I always found the extra $g$ in the average-reward Bellman equation a bit
mysterious. It's just the multiplier on the normalization constraint that the
discounted case gets for free.

In fact, the discounted objective is itself an average reward: $J_\pi$ is the
long-run average reward per step of the restart process from earlier, and the
discounted balance equations are its stationarity
conditions.<a href="test_value_functions.py#test_occupancy_is_restart_stationary" title="test_occupancy_is_restart_stationary" class="verified" target="_blank">✓</a>

**Entropy regularization.** Add $\tau$ times the policy's entropy, weighted by
the occupancy measure, to the objective: $-\tau \sum_{s,a} \mu(s,a) \log
\pi(a \mid s)$, which is concave in $\mu$. The same derivation goes through
with one extra term. Setting
$\partial_{\mu(s,a)} \mathcal{L} = 0$ gives $\tau \log \pi(a \mid s) = q_{\boldsymbol{\lambda}}(s,a) -
\lambda(s)$, so the policy is a softmax of $q_{\boldsymbol{\lambda}}/\tau$, and its normalization forces
$\lambda(s) = \tau \log \sum_a \exp\left( q_{\boldsymbol{\lambda}}(s,a) / \tau \right)$, the "soft"
Bellman equation.<a href="test_value_functions.py#test_entropy_regularized" title="test_entropy_regularized" class="verified" target="_blank">✓</a>
[Neu, Jonsson, and Gómez (2017)](https://arxiv.org/abs/1705.07798) work out the
general version of this story.

**Other dynamic programs.** Nothing here was specific to reinforcement
learning. Any dynamic program that computes a total over paths has a
"value function," and it's what backpropagation computes when you run it on the
program that computes the total.
For example, the backward algorithm for HMMs and the outside algorithm for
grammars are backprop applied to the forward and inside algorithms
([Eisner, 2016](https://www.cs.jhu.edu/~jason/papers/eisner.spnlp16.pdf)).

**Function approximation.** Restricting the multipliers to a linear family,
$\boldsymbol{\lambda} = \boldsymbol{\Phi} \mathbf{w}$, gives the approximate linear programming approach to
dynamic programming
([de Farias and Van Roy, 2003](https://doi.org/10.1287/opre.51.6.850.24925)).
More generally, a learned critic is a learned *approximation of the
multipliers*. Gradient TD is a concrete case: its auxiliary weight vector is the
dual variable of a saddle-point problem
([Liu et al., 2015](https://auai.org/uai2015/proceedings/papers/38.pdf)).<a href="test_value_functions.py#test_gradient_td_auxiliary_is_dual_variable" title="test_gradient_td_auxiliary_is_dual_variable" class="verified" target="_blank">✓</a> The analogy also runs in the other direction: approximating
backprop's intermediate gradients with a learned function is what "synthetic
gradients" do
([Jaderberg et al., 2017](https://arxiv.org/abs/1608.05343)). I suspect that
the two literatures have more to teach each other.


## Summary

The value function does not have to be introduced as a definition.

* It's a vector of Lagrange multipliers, one for each balance equation in a
  formulation of policy search where the occupancy measure is an intermediate
  variable.

* The Bellman equation is the condition $\partial_{\boldsymbol{\delta}} \mathcal{L} = 0$, and
  policy evaluation is the backward pass. The forward and backward passes are
  linear solves with the same matrix, $\mathbf{I} - \gamma \mathbf{P}_\pi$, from
  opposite sides, because the constraints are cyclic.

* As a multiplier, $v_\pi(s)$ is a derivative, $\mathrm{d}J_\pi / \mathrm{d}b(s)$:
  how much the return changes when extra probability mass shows up in state
  $s$. So backprop through the program for $J_\pi$ computes the value function.

* The policy gradient theorem is the Lagrangian's gradient with respect to the
  policy, once the forward and backward passes have run: the total derivative of
  the return equals a partial derivative of the Lagrangian.

* The optimal value function is the solution of the dual linear program, the
  advantage is the (negated) dual slack, and policy iteration is a
  block-coordinate method for the Lagrangian. In a picture, the value polytope
  and the dual feasible region meet only at $\mathbf{v}^*$. The dual region is
  convex because its constraints hold for every action; the polytope needn't
  be, because its upper bound asks only for some action.

* Actor–critic methods solve the backward pass inexactly. The critic's error
  biases the policy gradient through $\mathbf{M}_\pi \mathbf{e}$, which is why
  the critic runs on a faster timescale, and only the part of the error that the
  policy's score functions can see matters.

* The same calculation covers average reward, entropy regularization and
  function approximation. And once the problem is a linear program, its
  toolbox applies: restarted primal–dual hybrid gradient (PDHG) with a primal weight converges where naive
  saddle-point methods stall.

* The notation can follow the program: bare symbols are its free variables, a
  subscript $\pi$ marks what the policy determines, and $\mathrm{d}$ versus
  $\partial$ says whether a derivative goes through the solve.


## Further Reading

The linear programming formulation of MDPs is old, and its dual is in every
operations research textbook. What I think is underappreciated is that the dual
variables are the *same* value functions that the rest of RL uses for
everything else.

> Alan S. Manne. (1960)
> [Linear Programming and Sequential Decisions](https://doi.org/10.1287/mnsc.6.3.259). *Management Science*, 6(3), 259–267.

> Martin L. Puterman. (1994)
> [*Markov Decision Processes: Discrete Stochastic Dynamic Programming*](https://doi.org/10.1002/9780470316887). Chapter 6.

Wang et al. study the primal side of this story in depth, developing dynamic
programming algorithms that work with occupancy measures instead of value
functions.

> Tao Wang, Daniel Lizotte, Michael Bowling, and Dale Schuurmans. (2008)
> [Dual Representations for Dynamic Programming](https://webdocs.cs.ualberta.ca/~dale/papers/dualdp.pdf).

The successor representation is from Dayan, and successor features, which
use it to transfer a policy's values to new reward weights, are from Barreto et al.

> Peter Dayan. (1993)
> [Improving Generalization for Temporal Difference Learning: The Successor Representation](https://doi.org/10.1162/neco.1993.5.4.613). *Neural Computation*, 5(4), 613–624.

> André Barreto, Will Dabney, Rémi Munos, Jonathan J. Hunt, Tom Schaul, Hado van Hasselt, and David Silver. (2017)
> [Successor Features for Transfer in Reinforcement Learning](https://arxiv.org/abs/1606.05312). *NeurIPS*.

The value polytope in the figure, and the fact that its walls are made of
line segments, are from Dadashi et al.

> Robert Dadashi, Adrien Ali Taïga, Nicolas Le Roux, Dale Schuurmans, and Marc G. Bellemare. (2019)
> [The Value Function Polytope in Reinforcement Learning](https://arxiv.org/abs/1901.11524). *ICML*.

Several RL algorithms turn out to be optimization methods in disguise, and the
connection has paid off. Gradient TD's auxiliary weight vector is the dual
variable of a convex–concave saddle-point problem, which gave the first
finite-sample bounds for the family and new, faster variants (Liu et al.).
Policy iteration is the exact semismooth Newton method on the Bellman equation,
with local quadratic convergence (Gargiani et al.). The compatible critic's weights
are the natural policy gradient, which moves toward the greedy action that one
step of policy iteration would choose (Kakade). And SBEED smooths the Bellman optimality equation into a primal–dual
problem with convergence guarantees under nonlinear function approximation
(Dai et al.).

> Bo Liu, Ji Liu, Mohammad Ghavamzadeh, Sridhar Mahadevan, and Marek Petrik. (2015)
> [Finite-Sample Analysis of Proximal Gradient TD Algorithms](https://auai.org/uai2015/proceedings/papers/38.pdf). *UAI*.

> Matilde Gargiani, Andrea Zanelli, Dominic Liao-McPherson, Tyler Summers, and John Lygeros. (2022)
> [Dynamic Programming Through the Lens of Semismooth Newton-Type Methods](https://arxiv.org/abs/2203.08678).

> Sham M. Kakade. (2002)
> [A Natural Policy Gradient](https://papers.nips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html). *NeurIPS*.

> Bo Dai, Albert Shaw, Lihong Li, Lin Xiao, Niao He, Zhen Liu, Jianshu Chen, and Le Song. (2018)
> [SBEED: Convergent Reinforcement Learning with Nonlinear Function Approximation](https://arxiv.org/abs/1712.10285). *ICML*.

In continuous-time optimal control, the analogous story is Pontryagin's
maximum principle, where the multipliers are called *costates*. Ben Recht has a
great post on the connection to backprop.

> Ben Recht. (2016)
> [Mates of Costate](http://www.argmin.net/2016/05/18/mates-of-costate/).

The same method of Lagrange multipliers also explains backpropagation, which I
wrote about in an earlier post.

> Tim Vieira. (2017)
> [Backprop Is Not Just the Chain Rule](https://timvieira.github.io/blog/backprop-is-not-just-the-chain-rule/).


## Code

Every ✓ in this post links to the check behind it, and all of them live in
[this article's repository](https://github.com/timvieira/value-functions-are-lagrange-multipliers). To run them yourself:

```bash
git clone https://github.com/timvieira/value-functions-are-lagrange-multipliers.git
cd value-functions-are-lagrange-multipliers
pip install numpy scipy pytest torch    # PyTorch is only for the backprop check
make test                               # all the checks, in a few seconds
```

| File | What's in it |
|---|---|
| [test_value_functions.py](https://github.com/timvieira/value-functions-are-lagrange-multipliers/blob/main/test_value_functions.py) | The `MDP` class, and one test per claim, in the order the post makes them |
| [saddle_lp.py](https://github.com/timvieira/value-functions-are-lagrange-multipliers/blob/main/saddle_lp.py) | The saddle-point solvers and their comparison (`make compare` prints it) |

The `MDP` class uses the post's notation. Here is the part of it the post is about: the
program, its Lagrangian and the two passes. The rest of the class adds the optimal values and
the two linear programs.

```python
class MDP:
    "A random finite MDP: p[s,a,s'] = p(s'|s,a), rewards r[s,a], initial distribution p0."

    def __init__(self, S=12, A=4, γ=0.9, seed=0):
        self.rng = np.random.default_rng(seed)
        self.S, self.A, self.γ, self.I = S, A, γ, np.eye(S)
        self.p = self.rng.dirichlet(np.full(S, 0.3), size=(S, A))
        self.r = self.rng.uniform(-1, 1, size=(S, A))
        self.p0 = self.rng.dirichlet(np.ones(S))                  # p0 > 0 everywhere

    @property
    def b(self):
        "Restart mass, b = (1-γ) p0."
        return (1 - self.γ) * self.p0

    def policy(self):
        "A random stochastic policy π[s,a]."
        return self.rng.dirichlet(np.ones(self.A), size=self.S)

    def r_π(self, π): return np.einsum('sa,sa->s', π, self.r)
    def P_π(self, π): return np.einsum('sa,sat->st', π, self.p)

    # The program and its Lagrangian

    def δ_π(self, π, b=None):
        "Forward pass: the occupancy measure, δᵀ = bᵀ + γ δᵀ P_π."
        return np.linalg.solve(self.I - self.γ * self.P_π(π).T, self.b if b is None else b)

    def J(self, π, δ=None):
        "The objective J(π, δ) = δᵀ r_π.  Without δ, the return J_π = J(π, δ_π)."
        return (self.δ_π(π) if δ is None else δ) @ self.r_π(π)

    def constraint(self, π, δ):
        "bᵀ + γ δᵀ P_π - δᵀ, which is zero at δ = δ_π."
        return self.b + self.γ * δ @ self.P_π(π) - δ

    def L(self, π, δ, λ):
        "The Lagrangian, L(π, δ, λ) = J(π, δ) + (bᵀ + γ δᵀ P_π - δᵀ) λ."
        return self.J(π, δ) + self.constraint(π, δ) @ λ

    def grad_L(self, π, δ, λ):
        "Partial derivatives of L with respect to π, δ, λ."
        q = self.q(λ)
        return (δ[:, None] * q,                 # ∂L/∂π(a|s) = δ(s) q(s,a)
                (π * q).sum(axis=1) - λ,        # ∂_δ L = 0  <=>  λ = v_π  (backward pass)
                self.constraint(π, δ))          # ∂_λ L = 0  <=>  δ = δ_π  (forward pass)

    # Values

    def v_π(self, π):
        "Backward pass: λ = r_π + γ P_π λ."
        return np.linalg.solve(self.I - self.γ * self.P_π(π), self.r_π(π))

    def q(self, λ):
        "One-step lookahead with multipliers λ: q(s,a) = r(s,a) + γ Σ_s' p(s'|s,a) λ(s')."
        return self.r + self.γ * self.p @ λ

    def q_π(self, π): return self.q(self.v_π(π))
```

With it, the policy gradient theorem is a three-line check: the partial derivative of
$\mathcal{L}$ with respect to $\pi$, taken at the solutions of the forward and backward
passes, matches a finite-difference derivative of the return.

```python
def test_policy_gradient_theorem():
    "dJ_π/dπ(a|s) = ∂L/∂π(a|s) at δ = δ_π, λ = v_π, which is δ_π(s) q_π(s,a)."
    M = MDP()
    π = M.policy()
    dπ = M.grad_L(π, M.δ_π(π), M.v_π(π))[0]
    assert np.allclose(dπ, M.δ_π(π)[:, None] * M.q_π(π))
    assert np.allclose(dπ, fd_grad(M.J, π), atol=1e-8)
```
