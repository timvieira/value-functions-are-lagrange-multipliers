title: Value Functions Are Not Just Expected Returns
date: 2026-12-18
comments: true
tags: RL, Lagrange-multipliers, optimization, linear-programming, implicit-function-theorem, gradient

<macros>
\newcommand{\pol}{\pi}
\newcommand{\param}{\theta}
\newcommand{\bparam}{\boldsymbol{\theta}}
\newcommand{\bfeat}{\boldsymbol{\phi}}
\newcommand{\disc}{\gamma}
\newcommand{\trans}{p}
\newcommand{\Trans}{P}
\newcommand{\bTrans}{\mathbf{P}}
\newcommand{\init}{p_0}
\newcommand{\binit}{\mathbf{p}_0}
\newcommand{\rew}{r}
\newcommand{\brew}{\mathbf{r}}
\newcommand{\restart}{b}
\newcommand{\brestart}{\mathbf{b}}
\newcommand{\ret}{J}
\newcommand{\occ}{\delta}
\newcommand{\bocc}{\boldsymbol{\delta}}
\newcommand{\mult}{\lambda}
\newcommand{\bmult}{\boldsymbol{\lambda}}
\newcommand{\val}{v}
\newcommand{\bval}{\mathbf{v}}
\newcommand{\qval}{q}
\newcommand{\sr}{M}
\newcommand{\bsr}{\mathbf{M}}
\newcommand{\bFeat}{\boldsymbol{\Phi}}
\newcommand{\bsucfeat}{\boldsymbol{\Psi}}
\newcommand{\bweight}{\mathbf{w}}
\newcommand{\Lag}{\mathcal{L}}
\newcommand{\freq}{\mu}
\newcommand{\slack}{\eta}
\newcommand{\Bellman}{T}
\newcommand{\btd}{\mathbf{e}}
\newcommand{\bFisher}{\mathbf{F}}
\newcommand{\temp}{\tau}
\newcommand{\gain}{g}
\newcommand{\bias}{h}
\newcommand{\E}{\mathbb{E}}
\newcommand{\bI}{\mathbf{I}}
\newcommand{\bzero}{\mathbf{0}}
\newcommand{\bA}{\mathbf{A}}
\newcommand{\bx}{\mathbf{x}}
\newcommand{\by}{\mathbf{y}}
\newcommand{\defeq}{\overset{\small\text{def}}{=}}
</macros>

<symbols>
\pol :: The policy: $\pol(a \mid s)$ is the probability of taking action $a$ in state $s$.
\pol^* :: An optimal policy, which maximizes $\ret_\pol$. It is greedy with respect to $\qval^*$.
\pol_\param :: A parametric policy with parameters $\param$, e.g., log-linear: $\pol_\param(a \mid s) \propto \exp\big(\bparam^\top \bfeat(s,a)\big)$.
\param :: The parameters of the policy $\pol_\param$.
\bparam :: The parameters of the policy $\pol_\param$.
\bfeat :: The features of a state–action pair, $\bfeat(s,a)$, used by a log-linear policy.
\disc :: The discount factor, $0 \le \disc < 1$.
\trans :: The transition probabilities: $\trans(s' \mid s,a)$ is the probability of moving to $s'$ after taking action $a$ in state $s$.
\init :: The initial-state distribution.
\binit :: The initial-state distribution, as a vector.
\rew :: The reward: $\rew(s,a)$ is the reward for taking action $a$ in state $s$.
\brestart :: The restart mass, $\brestart \defeq (1-\disc)\, \binit$: the right-hand side of the balance equations.
\restart :: The restart mass, $\restart(s) \defeq (1-\disc)\, \init(s)$: the right-hand side of the balance equations.
\brew_\pol :: The policy's expected reward in each state, $\rew_\pol(s) \defeq \sum_a \pol(a \mid s)\, \rew(s,a)$.
\rew_\pol :: The policy's expected reward in state $s$, $\rew_\pol(s) \defeq \sum_a \pol(a \mid s)\, \rew(s,a)$.
\brew_{\pol^*} :: The optimal policy's expected reward in each state: $\brew_\pol$ with $\pol = \pol^*$.
\bTrans_\pol :: The policy's state-to-state transition matrix, $\Trans_\pol(s,s') \defeq \sum_a \pol(a \mid s)\, \trans(s' \mid s,a)$.
\bTrans_{\pol^*} :: The optimal policy's state-to-state transition matrix: $\bTrans_\pol$ with $\pol = \pol^*$.
\Trans_\pol :: The policy's state-to-state transition matrix, $\Trans_\pol(s,s') \defeq \sum_a \pol(a \mid s)\, \trans(s' \mid s,a)$.
\ret_\pol :: The return of $\pol$: the normalized expected discounted reward, $\ret_\pol \defeq (1-\disc)\, \E\left[ \sum_{t=0}^\infty \disc^t \, \rew(s_t, a_t) \right] = \bocc_\pol^\top \brew_\pol$.
\ret_{\pol_\param} :: The return of the parametric policy $\pol_\param$, a function of $\param$.
\ret_{\pol^*} :: The return of an optimal policy, $\ret^*$.
\ret^* :: The optimal return, $\ret^* = \max_\pol \ret_\pol = \brestart^\top \bval^*$.
\ret :: The objective of the constrained problem, $\ret(\pol, \bocc) \defeq \bocc^\top \brew_\pol$, a function of the policy and a free vector $\bocc$.
\bocc_\pol :: The occupancy measure of $\pol$: the solution of the balance equations, $\bocc_\pol^\top = \brestart^\top + \disc\, \bocc_\pol^\top \bTrans_\pol$.
\occ_\pol :: The occupancy measure of $\pol$: the solution of the balance equations, $\occ_\pol(s') = \restart(s') + \disc \sum_s \occ_\pol(s)\, \Trans_\pol(s,s')$.
\bocc_{\pol^*} :: The occupancy measure of an optimal policy $\pol^*$.
\occ_{\pol^*} :: The occupancy measure of an optimal policy $\pol^*$.
\pol_1 :: One of two policies whose occupancy measures are averaged.
\pol_2 :: One of two policies whose occupancy measures are averaged.
\occ_{\pol_1} :: The occupancy measure of $\pol_1$.
\occ_{\pol_2} :: The occupancy measure of $\pol_2$.
\bocc :: A free vector of state masses, which the balance equations pin to $\bocc_\pol$.
\occ :: A free vector of state masses, which the balance equations pin to $\bocc_\pol$.
\Lag :: The Lagrangian of the program for the return, $\Lag(\pol, \bocc, \bmult) \defeq \bocc^\top \brew_\pol + \left( \brestart^\top + \disc\, \bocc^\top \bTrans_\pol - \bocc^\top \right) \bmult$; In the linear program, $\Lag(\freq, \bmult, \slack)$ is that program's own Lagrangian, a different function with the same balance multipliers $\bmult$.
\bmult :: The multipliers, one per balance equation. The backward pass sets them to $\bval_\pol$. At the optimum of the linear program, they are $\bval^*$.
\mult :: The multipliers, one per balance equation. The backward pass sets them to $\bval_\pol$. At the optimum of the linear program, they are $\bval^*$.
\bmult_\pol :: The solution of the backward pass for $\pol$, which is $\bval_\pol$.
\bmult^* :: The solution of the dual linear program, which is $\bval^*$.
\bmult_0 :: The critic's initial estimate of the multipliers.
\bval_\pol :: The value function of $\pol$: the solution of the backward pass, $\bval_\pol = \brew_\pol + \disc \bTrans_\pol \bval_\pol$.
\val_\pol :: The value function of $\pol$: $\val_\pol(s)$ is the expected discounted reward of following $\pol$ from state $s$.
\bval_{\pol^*} :: The value function of an optimal policy, which is $\bval^*$.
\bval^* :: The optimal value function: the solution of the Bellman optimality equation, $\val^*(s) = \max_a \qval^*(s,a)$.
\val^* :: The optimal value function: the solution of the Bellman optimality equation, $\val^*(s) = \max_a \qval^*(s,a)$.
\bval :: A saddle-point method's current estimate of $\bval^*$: its iterate for $\bmult$.
\qval_\pol :: The action value of $\pol$, $\qval_\pol(s,a) \defeq \rew(s,a) + \disc \sum_{s'} \trans(s' \mid s,a)\, \val_\pol(s')$.
\qval^* :: The optimal action value: the action value $\qval_\pol$ of an optimal policy.
\qval_{\bmult} :: The one-step lookahead, $\qval_{\bmult}(s,a) \defeq \rew(s,a) + \disc \sum_{s'} \trans(s' \mid s,a)\, \mult(s')$.
\qval_{\bval_\pol} :: The one-step lookahead with $\bmult = \bval_\pol$, which is the action value $\qval_\pol$.
\hat{\qval} :: The critic's estimate of the action value, as used by the actor.
\bsr_\pol :: The successor representation, $\bsr_\pol \defeq (\bI - \disc \bTrans_\pol)^{-1}$.
\sr_\pol :: The successor representation, $\bsr_\pol \defeq (\bI - \disc \bTrans_\pol)^{-1}$: $\sr_\pol(s, s')$ is the expected discounted number of visits to $s'$ starting from $s$.
\bFeat :: A matrix of state features, one row per state.
\bsucfeat_\pol :: The successor features, $\bsucfeat_\pol = \bsr_\pol \bFeat$.
\bweight :: A vector of weights on features.
\freq :: The state–action frequencies, $\freq(s,a) \defeq \occ(s)\, \pol(a \mid s)$: the variables of the linear program.
\freq^* :: The optimal state–action frequencies, $\freq^*(s,a) = \occ_{\pol^*}(s)\, \pol^*(a \mid s)$.
\slack :: The multipliers on the nonnegativity constraints $\freq(s,a) \ge 0$; the slack $\slack(s,a) = \mult(s) - \qval_{\bmult}(s,a)$.
\slack^* :: The optimal slack, the negated optimal advantage: $\slack^*(s,a) = \val^*(s) - \qval^*(s,a)$.
\Bellman :: The Bellman optimality operator: the right side of the Bellman optimality equation, with $\bmult$ in place of $\bval^*$.
\btd :: The critic's expected temporal-difference error, $\btd = \brew_\pol + \disc \bTrans_\pol \bmult - \bmult$.
\bFisher_\param :: The Fisher information matrix of the policy, weighted by $\freq$.
\temp :: The temperature: the weight on the entropy regularizer.
\gain :: The multiplier on the normalization constraint $\sum_{s,a} \freq(s,a) = 1$ in the average-reward problem.
\gain^* :: The optimal average reward: the optimal multiplier on the normalization constraint.
\bias^* :: The optimal balance multipliers for the average-reward problem, which satisfy the average-reward Bellman equation.
</symbols>

The value function is usually introduced as an expected return: $\val_\pol(s)$ is
the expected discounted reward of following the policy $\pol$ from state $s$.
That's a perfectly good definition, but there is another one that explains
quite a bit: the value function is a
[Lagrange multiplier](https://en.wikipedia.org/wiki/Lagrange_multiplier).
Write the return of a policy as a constrained optimization problem, whose
constraints say how probability flows between states. The value function is
the multiplier on those constraints, so $\val_\pol(s)$ is the *marginal value* of
probability in state $s$: how much the return changes per extra unit of
probability that arrives there.

Several standard results follow from this view:

* **[Value functions](#value-functions-by-the-method-of-lagrange-multipliers).**
  Policy evaluation is the backward pass of the program for the return, so
  backprop computes the value function, and the policy gradient theorem falls
  out in a few lines.

* **[Optimal value functions](#the-optimal-value-function-is-the-optimal-multiplier).**
  The optimal value function is the optimal multiplier: it solves the dual of
  a linear program over state–action frequencies, and at the optimum the negated
  advantage is the slack in the dual's constraints.

* **[Algorithms](#algorithms-are-strategies-for-the-lagrangian).** Policy
  iteration, actor–critic and saddle-point methods differ in which optimality
  conditions they solve exactly, and which they solve only approximately.

* **[Generalizations](#generalizations).** The same approach extends to average
  reward, entropy regularization, constraints and function approximation.

None of these facts is new on its own (the linear programming view goes back
to [Manne, 1960](https://doi.org/10.1287/mnsc.6.3.259)), but I don't often see them presented together, as
consequences of one idea. These connections have been in the back of my mind
for about a decade, and this post is where I finally work them all out. That
makes it longer than my usual posts, partly thanks to AI helpers, which made it
easy to chase down every loose end and to test every claim. The tests double
as clean reference code for everything in the post: one small `MDP` class with
the program, its Lagrangian and both passes, written in the post's notation
(see [Code](#code)). The main thread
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
initial-state distribution $\init(s)$, transition probabilities $\trans(s' \mid s,
a)$, rewards $\rew(s,a)$, and a discount factor $0 \le \disc < 1$. A policy
$\pol(a \mid s)$ picks actions, and we want the policy with the largest
(normalized<footnote>The factor $(1-\disc)$ makes the weights
$(1-\disc)\disc^t$ sum to one, so $\ret_\pol$ is a weighted *average* of rewards, on
the same scale as $\rew$. It doesn't change which policy is best.</footnote>)
discounted return,

$$
\ret_\pol \defeq (1-\disc)\, \E\left[ \sum_{t=0}^\infty \disc^t \, \rew(s_t, a_t) \right]
$$

where $s_0 \sim \init$, $a_t \sim \pol(\cdot \mid s_t)$, and $s_{t+1} \sim
\trans(\cdot \mid s_t, a_t)$.

The usual story introduces the value function $\val_\pol(s)$ as the expected
return starting from state $s$, shows that it satisfies the Bellman equation,

$$
\val_\pol(s) = \sum_a \pol(a \mid s) \left( \rew(s,a) + \disc \sum_{s'} \trans(s' \mid s, a) \, \val_\pol(s') \right)
$$

and defines the **action value**

$$
\qval_\pol(s,a) \defeq \rew(s,a) + \disc \sum_{s'} \trans(s' \mid s,a)\, \val_\pol(s')
$$

and the **advantage**, $\qval_\pol(s,a) - \val_\pol(s)$.

Then come the theorems: the policy gradient theorem, policy improvement, the
linear programming formulation, ... each usually with its own proof. Here, we
derive them with Lagrange multipliers instead.


## Value Functions by the Method of Lagrange Multipliers

If we were writing *a program* to compute $\ret_\pol$, we wouldn't simulate
infinitely long trajectories. We'd compute how often the policy visits each
state, and average the rewards under that distribution. Vectors and matrices
make this compact: a bold lowercase letter is a vector with one entry per
state, and a bold uppercase letter is a matrix. For a fixed policy, collect
the expected reward in each state and the probability of moving from $s$ to
$s'$ in one step,

$$
\begin{align*}
\rew_\pol(s) &\defeq \sum_a \pol(a \mid s)\, \rew(s,a) \\
\Trans_\pol(s, s') &\defeq \sum_a \pol(a \mid s)\, \trans(s' \mid s, a)
\end{align*}
$$

into the vector $\brew_\pol$ and the matrix $\bTrans_\pol$, and write the
**restart mass** $\brestart \defeq (1-\disc)\, \binit$. In code,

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

In math, $\ret_\pol = \bocc_\pol^\top \brew_\pol$, where
$\bocc_\pol$ is the unique solution to the **balance
equations**, written, as usual for distributions, with $\bocc_\pol$ as a
row vector that multiplies $\bTrans_\pol$ from the left,<a href="test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility" class="verified" target="_blank">✓</a>

$$
\bocc_\pol^\top = \brestart^\top + \disc\, \bocc_\pol^\top \bTrans_\pol
$$

The vector $\bocc_\pol$ is called the (discounted) **occupancy
measure**. Read the balance equations one entry at a time,

$$
\occ_\pol(s') = \restart(s') + \disc \sum_s \occ_\pol(s)\, \Trans_\pol(s, s')
$$

and they say that the probability mass in state $s'$ either arrived by a
restart, $\restart(s') = (1-\disc)\, \init(s')$, or flowed in along a transition
(possibly from $s'$ itself). The restart is literal: $\bocc_\pol$ is
the stationary distribution of the process that, at every step, jumps to a
fresh state $s \sim \init$ with probability $1-\disc$, and otherwise follows
$\pol$ and $\trans$.<a href="test_value_functions.py#test_occupancy_is_restart_stationary" title="test_occupancy_is_restart_stationary" class="verified" target="_blank">✓</a><footnote>Equivalently,
$\occ_\pol(s) = (1-\disc) \sum_{t=0}^\infty \disc^t \Pr[s_t = s]$: a visit at time
$t$ counts $\disc^t$, and the factor $(1-\disc)$ makes the weights sum to
one.<a href="test_value_functions.py#test_occupancy_series" title="test_occupancy_series" class="verified" target="_blank">✓</a> Summing the balance equations over $s'$
gives the same normalization: the total mass $m = \sum_s \occ_\pol(s)$ satisfies
$m = (1-\disc) + \disc m$, so $m = 1$,<a href="test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility" class="verified" target="_blank">✓</a> and we never need to add a sum-to-one
constraint (but see the average-reward case
<a href="#vf-generalizations">below</a>). A related reading *ends* the episode
with probability $1-\disc$ at each step, e.g., by moving to an absorbing state
with zero reward. Then $\occ_\pol(s)$ is $(1-\disc)$ times the expected number of
visits to $s$ before the episode ends.<a href="test_value_functions.py#test_occupancy_absorbing_reading" title="test_occupancy_absorbing_reading" class="verified" target="_blank">✓</a> That is *not* the stationary
distribution of the chain with the absorbing state, which puts all its mass on
the absorbing state, so the restart version is the one to keep in
mind.</footnote>

Putting the two pieces together gives policy optimization as a constrained
optimization problem. Its objective is $\ret(\pol, \bocc) \defeq
\bocc^\top \brew_\pol$, a function of the policy and of a
free vector $\bocc$ that the constraints pin to
$\bocc_\pol$; the policy enters through $\brew_\pol$ and
$\bTrans_\pol$.

$$
\begin{align*}
\underset{\pol}{\text{argmax}}\ & \ret(\pol, \bocc) \\
\text{s.t.} \quad
\bocc^\top &= \brestart^\top + \disc\, \bocc^\top \bTrans_\pol
\end{align*}
$$

The variables fall into three categories:

* **input variables** ($\pol$): the policy.

* **intermediate variables** ($\bocc$): defined by the balance
  equations. They are *cyclic* ($\occ(s')$ can depend on itself, through
  other states), so computing $\bocc$ takes a linear solve rather
  than a single sweep.

* **output variable** ($\ret$): the expected reward under $\bocc$ and $\pol$.

(We also need $\pol(\cdot \mid s)$ to be a distribution. I'll ignore that
constraint until the policy needs optimizing.)

<details class="derivation" markdown="1">
<summary>Notation</summary>

The notation keeps the program's variables apart from the values
they take once the constraints are solved.

* Bare symbols are free variables of the program: $\pol$,
  $\bocc$, the multipliers $\bmult$, and the
  objective $\ret(\pol, \bocc)$.

* A subscript $\pol$ marks a quantity that the policy determines, either
  directly, like $\brew_\pol$ and $\bTrans_\pol$, or by solving the
  constraints, like $\bocc_\pol$ and the return $\ret_\pol =
  \ret(\pol, \bocc_\pol)$. A star marks the optimum, as in $\pol^*$
  and $\ret^*$.

* $\partial_{\bmult} \Lag$ is short for the partial
  derivative $\partial \Lag / \partial \bmult$, which
  holds the other free variables fixed.

</details>

### The Lagrangian

Attach a multiplier $\mult(s')$ to each balance equation, i.e., a vector
$\bmult$ of multipliers:

$$
\Lag(\pol, \bocc, \bmult)
\defeq \bocc^\top \brew_\pol
+ \left( \brestart^\top + \disc\, \bocc^\top \bTrans_\pol - \bocc^\top \right) \bmult
$$

Let's look at the partial derivatives of $\Lag$, one variable type
at a time.<a href="test_value_functions.py#test_lagrangian_gradients" title="test_lagrangian_gradients, test_vector_form" class="verified" target="_blank">✓</a>

**Multipliers** ($\bmult$): Setting the gradient with respect to the
multipliers to zero gives back the constraints,

$$
\begin{align*}
\partial_{\bmult} \Lag = 0
\quad&\Leftrightarrow\quad
\bocc^\top = \brestart^\top + \disc\, \bocc^\top \bTrans_\pol \\
&\Leftrightarrow\quad
\bocc^\top = \brestart^\top (\bI - \disc \bTrans_\pol)^{-1}
\end{align*}
$$

So $\bocc$ must be the occupancy measure,
$\bocc = \bocc_\pol$.<a href="test_value_functions.py#test_forward_pass_is_occupancy" title="test_forward_pass_is_occupancy" class="verified" target="_blank">✓</a>
This is the **forward pass**: it computes the intermediate variables from the
inputs. (The names come from backpropagation, and the connection becomes literal
[shortly](#what-does-the-multiplier-mean).)

**Intermediate variables** ($\bocc$): Setting the gradient with
respect to the intermediate variables to zero tells us what to do with the
multipliers,

$$
\begin{align*}
\partial_{\bocc} \Lag = 0
\quad&\Leftrightarrow\quad
\bmult = \brew_\pol + \disc\, \bTrans_\pol \bmult \\
&\Leftrightarrow\quad
\bmult = (\bI - \disc \bTrans_\pol)^{-1}\, \brew_\pol
\end{align*}
$$

Written out one entry at a time, the condition is

$$
\mult(s) = \sum_a \pol(a \mid s) \left( \rew(s,a) + \disc \sum_{s'} \trans(s' \mid s, a)\, \mult(s') \right)
$$

This is the Bellman equation for $\pol$, so its unique solution is $\bmult_\pol =
\bval_\pol$, the vector of values $\val_\pol(s)$.<a href="test_value_functions.py#test_backward_pass_is_policy_evaluation" title="test_backward_pass_is_policy_evaluation" class="verified" target="_blank">✓</a>
Policy evaluation is the **backward pass**: it propagates credit from the rewards
back to the states that lead to them.

The expression in parentheses will keep coming back, so let's name it. For any
multipliers $\bmult$, the **one-step lookahead** is

$$
\qval_{\bmult}(s,a) \defeq \rew(s,a) + \disc \sum_{s'} \trans(s' \mid s,a)\, \mult(s')
$$

the reward for taking $a$ in $s$, plus the discounted multiplier of where it
lands. With it, the backward pass reads $\mult(s) = \sum_a \pol(a \mid s)\,
\qval_{\bmult}(s,a)$, and at its solution it is the action value,
$\qval_{\bval_\pol} = \qval_\pol$.

Notice that both passes use the same matrix, from opposite sides. The forward
pass multiplies by $(\bI - \disc \bTrans_\pol)^{-1}$ from the left,
pushing probability mass forward along transitions, and the backward pass
multiplies by it from the right, pulling credit backward along the same
transitions. Both come from the part of $\Lag$ that couples the two blocks,
$-\bocc^\top (\bI - \disc \bTrans_\pol) \bmult$. In
fact, the two passes are the two ways to group one product,

$$
\ret_\pol = \brestart^\top (\bI - \disc \bTrans_\pol)^{-1}\, \brew_\pol
$$

Grouping the left pair first gives $\bocc_\pol^\top \brew_\pol$
(forward), and grouping the right pair first gives $\brestart^\top
\bval_\pol$ (backward).<a href="test_value_functions.py#test_vector_form" title="test_vector_form" class="verified" target="_blank">✓</a>
Note that $\bval_\pol$ keeps its usual, unnormalized definition: the
$(1-\disc)$ in $\ret_\pol$ lives in
$\brestart$.<a href="test_value_functions.py#test_occupancy_and_utility" title="test_occupancy_and_utility" class="verified" target="_blank">✓</a>

Also, $\bocc$ dropped out. The Lagrangian is linear in
$\bocc$, so the multipliers don't depend on where the policy actually goes. We
can evaluate a policy in states that it never visits.<a href="test_value_functions.py#test_evaluation_in_unvisited_states" title="test_evaluation_in_unvisited_states" class="verified" target="_blank">✓</a>

**Input variables** ($\pol$): Here's where it pays off. The policy enters
the Lagrangian only through $\brew_\pol$ and $\bTrans_\pol$, so its
gradient is<a href="test_value_functions.py#test_lagrangian_gradients" title="test_lagrangian_gradients" class="verified" target="_blank">✓</a>

$$
\frac{\partial \Lag}{\partial \pol(a \mid s)}
= \occ(s)\, \qval_{\bmult}(s,a)
$$

which, once the forward and backward passes have set $\bocc = \bocc_\pol$ and
$\bmult = \bval_\pol$, is $\occ_\pol(s)\, \qval_\pol(s,a)$. Better yet, at that point
it equals the *total* derivative of the return.<footnote>A partial derivative ($\partial$) nudges one variable and
holds the others fixed; a total derivative ($\mathrm{d}$) lets the variables
that the constraints tie to it follow along.
For more, see Wikipedia on
[total derivatives with indirect dependencies](https://en.wikipedia.org/wiki/Derivative_%28multivariable_calculus%29#Example:_Differentiation_with_indirect_dependencies).</footnote>
The policy moves the return *directly*, through $\brew_\pol$ and
$\bTrans_\pol$, and *indirectly*, through $\bocc_\pol$. The total
derivative $\mathrm{d}\ret_\pol/\mathrm{d}\pol$ counts both, while the partial
derivative $\partial\Lag/\partial\pol$ counts only the direct one. The
right multipliers make the indirect effect vanish.

<div class="theorem" markdown="1">

**Proposition (policy gradient theorem):** For any policy $\pol$,<a href="test_value_functions.py#test_policy_gradient_theorem" title="test_policy_gradient_theorem" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} \ret_\pol}{\mathrm{d} \pol(a \mid s)}
= \left. \frac{\partial \Lag}{\partial \pol(a \mid s)} \right|_{\bocc = \bocc_\pol,\ \bmult = \bval_\pol}
= \occ_\pol(s)\, \qval_\pol(s,a)
$$

*Proof.* Since $\bocc_\pol$ satisfies the constraints, the second term of the Lagrangian
is zero, so $\ret_\pol = \Lag(\pol, \bocc_\pol, \bmult)$ for *any*
$\bmult$.<a href="test_value_functions.py#test_return_is_lagrangian_for_any_multipliers" title="test_return_is_lagrangian_for_any_multipliers" class="verified" target="_blank">✓</a> Differentiate both sides with respect to $\pol$, remembering that
$\bocc_\pol$ depends on $\pol$ (by the
[implicit function theorem](https://en.wikipedia.org/wiki/Implicit_function_theorem),
because $\bI - \disc \bTrans_\pol$ is invertible):<a href="test_value_functions.py#test_total_derivative_is_direct_plus_indirect" title="test_total_derivative_is_direct_plus_indirect" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} \ret_\pol}{\mathrm{d} \pol(a \mid s)}
= \frac{\partial \Lag}{\partial \pol(a \mid s)}
+ \sum_{s''} \frac{\partial \Lag}{\partial \occ(s'')}\, \frac{\mathrm{d} \occ_\pol(s'')}{\mathrm{d} \pol(a \mid s)}
$$

The second term is the indirect effect: it needs the derivative of the
occupancy measure with respect to the policy. But we get to choose
$\bmult$, and choosing $\bmult = \bval_\pol$ makes
$\partial_{\bocc} \Lag = 0$, so the indirect effect vanishes.
What's left is the direct effect, the partial derivative that we already
computed, $\occ_\pol(s)\, \qval_\pol(s,a)$. <span class="qed">$\blacksquare$</span>

</div>

That's the whole proof. Compare it with the usual proof, which unrolls the
Bellman equation and pushes the derivative through an infinite sum. The
Lagrangian version gives a reason $\qval_\pol$ shows up: it's assembled from the
multipliers of the constraints that the policy feeds into.

For a parameterized policy $\pol = \pol_\param$, the chain rule turns this into the
usual [likelihood-ratio form](https://timvieira.github.io/blog/the-likelihood-ratio-gradient/),
$\E_{s \sim \occ_\pol,\, a \sim \pol}\big[ \qval_\pol(s,a)\, \mathrm{d} \log \pol_\param(a \mid s) / \mathrm{d} \param \big]$,<a href="test_value_functions.py#test_parameterized_policy_gradient" title="test_parameterized_policy_gradient" class="verified" target="_blank">✓</a>
and for a log-linear policy,
$\pol_\param(a \mid s) \propto \exp\big(\bparam^\top \bfeat(s,a)\big)$, it is
$\sum_{s,a} \occ_\pol(s)\, \pol(a \mid s) \left( \qval_\pol(s,a) - \val_\pol(s) \right) \bfeat(s,a)$.<a href="test_value_functions.py#test_softmax_policy_gradient" title="test_softmax_policy_gradient" class="verified" target="_blank">✓</a>

<a id="wheres-the-advantage"></a>*Where's the advantage?* The constraint has more than one correct way to write
it. Since $\sum_a \pol(a \mid s) = 1$, we could have written its left-hand side
as $\sum_{a} \occ(s')\, \pol(a \mid s')$ instead of $\occ(s')$. That
Lagrangian has the same multipliers (its derivative with respect to $\occ(s')$
is $\sum_a \pol(a \mid s') = 1$, as before), but its gradient with respect to the
policy is $\occ_\pol(s) \left( \qval_\pol(s,a) - \val_\pol(s) \right)$ instead of $\occ_\pol(s)\,
\qval_\pol(s,a)$.<a href="test_value_functions.py#test_equivalent_constraint_gives_advantage" title="test_equivalent_constraint_gives_advantage" class="verified" target="_blank">✓</a>
The two differ by $\occ_\pol(s)\, \val_\pol(s)$, which is the same for every
action, so it's invisible to any change of the policy that keeps it a
distribution. In other words, the advantage form of the policy gradient, with its
baseline of $\bval_\pol$, comes from a choice about how to write down the
constraint.

### What Does the Multiplier Mean?

The textbook interpretation of a Lagrange multiplier is a **sensitivity**: how
much the objective changes per unit change in the constraint's right-hand side.
Here, that right-hand side is $\restart(s)$, the probability mass that enters state
$s$ by restarting.<footnote>Since $\brestart = (1-\disc)\binit$, the derivative with
respect to the initial distribution is $\mathrm{d}\ret_\pol / \mathrm{d}\init(s) =
(1-\disc)\, \val_\pol(s)$.<a href="test_value_functions.py#test_derivative_wrt_initial_distribution" title="test_derivative_wrt_initial_distribution" class="verified" target="_blank">✓</a></footnote>

<div class="theorem" markdown="1">

**Proposition (the value function is the marginal value of probability, and backprop computes it):**
Treat the restart mass $\brestart$ as an input of the program for $\ret_\pol$,
alongside the policy $\pol$. Then<a href="test_value_functions.py#test_value_is_marginal_value" title="test_value_is_marginal_value, test_backprop_computes_value_function" class="verified" target="_blank">✓</a>

$$
\frac{\mathrm{d} \ret_\pol}{\mathrm{d} \brestart} = \bval_\pol
$$

and reverse-mode automatic differentiation (backprop) of the program returns it
as the gradient for $\brestart$. The gradient that it returns for $\pol$ is the
policy gradient, $\occ_\pol(s)\, \qval_\pol(s,a)$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

$$
\ret_\pol = \bocc_\pol^\top \brew_\pol
= \brestart^\top (\bI - \disc \bTrans_\pol)^{-1}\, \brew_\pol
= \brestart^\top \bval_\pol
$$

which is linear in $\brestart$ with gradient $\bval_\pol$, since $\bval_\pol$
doesn't depend on $\brestart$. Backprop gets the same answer one step at a time.
The program solves the balance equations,
$\bocc_\pol = \bA^{-1} \brestart$ with
$\bA = \bI - \disc \bTrans_\pol^\top$, and returns
$\ret_\pol = \bocc_\pol^\top \brew_\pol$. Backprop starts at the
output, where the adjoint of $\bocc_\pol$ is
$\partial \ret / \partial \bocc = \brew_\pol$. The backward rule
for a linear solve $\by = \bA^{-1} \bx$ turns the adjoint
$\bar{\by}$ into $\bar{\bx} = \bA^{-\top} \bar{\by}$, so
the adjoint of $\brestart$ is
$(\bI - \disc \bTrans_\pol)^{-1} \brew_\pol = \bval_\pol$.
Backprop returns total derivatives, so the gradient for $\pol$ is
$\mathrm{d} \ret_\pol / \mathrm{d} \pol(a \mid s)$, which the policy gradient theorem
evaluates. <span class="qed">$\blacksquare$</span>

</details>

</div>

So $\val_\pol(s)$ is how much the return changes if a little extra probability mass
shows up in state $s$. That's precisely the informal meaning of "the value of
being in state $s$," and here it comes out as a derivative. It's a
total derivative, because the extra mass flows on through
$\bocc_\pol$ to every state that $s$ can reach: in automatic
differentiation terms, $\bval_\pol$ is the adjoint of $\brestart$, the gradient that the backward pass
carries back to it. And it
means we can compute the value function without ever writing down a Bellman
equation: differentiate the program for $\ret_\pol$, and an autodiff library that
knows nothing about MDPs carries out the backward pass.

<details class="derivation" markdown="1">
<summary>In code</summary>

The same program as before, in PyTorch, with `r`, `p`, `γ` and `I` as tensors, and with `π` and `b` as tensors that require gradients:<a href="test_value_functions.py#test_backprop_computes_value_function" title="test_backprop_computes_value_function" class="verified" target="_blank">✓</a>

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

Both passes share one matrix, and it has a name of its own. $\bsr_\pol \defeq (\bI -
\disc \bTrans_\pol)^{-1} = \sum_{t=0}^\infty \disc^t \bTrans_\pol^t$ is
the **successor representation** ([Dayan, 1993](https://doi.org/10.1162/neco.1993.5.4.613)): $\sr_\pol(s, s')$ is the expected
discounted number of visits to $s'$ starting from $s$. Each row of
$\bsr_\pol$, times $1-\disc$, is the occupancy measure of a run that
starts in that row's state, and $\bocc_\pol^\top = \brestart^\top
\bsr_\pol$ mixes the rows by the start distribution. Each column says how
much the values depend on the reward in that column's state, $\bval_\pol =
\bsr_\pol \brew_\pol$. Its entries are derivatives of both passes, and mixed
second derivatives of the return, $\ret_\pol = \brestart^\top \bsr_\pol \brew_\pol$,

$$
\sr_\pol(s, s') = \frac{\mathrm{d}\occ_\pol(s')}{\mathrm{d}\restart(s)} = \frac{\mathrm{d}\val_\pol(s)}{\mathrm{d}\rew_\pol(s')} = \frac{\mathrm{d}^2\ret_\pol}{\mathrm{d}\restart(s)\, \mathrm{d}\rew_\pol(s')}
$$

so the forward and backward passes are two readings of one table, the two
orders of differentiation. If the
rewards are linear in features, $\brew_\pol = \bFeat
\bweight$, then $\bval_\pol = \bsucfeat_\pol \bweight$, where
$\bsucfeat_\pol = \bsr_\pol \bFeat$ are the *successor
features* of [Barreto et al. (2017)](https://arxiv.org/abs/1606.05312), who put the features on transitions
$(s, a, s')$ rather than states.<a href="test_value_functions.py#test_successor_representation" title="test_successor_representation" class="verified" target="_blank">✓</a>


## The Optimal Value Function Is the Optimal Multiplier

So far, the policy has been fixed. What about optimizing it? Let's put $\pol$
back in as a decision variable, along with its constraints, $\pol(a \mid s) \ge
0$ and $\sum_a \pol(a \mid s) = 1$. As written, the problem is not convex: the
constraints multiply $\bocc$ by $\pol$. But there's Manne's classic
trick ([1960](https://doi.org/10.1287/mnsc.6.3.259)). Change variables to the joint state–action frequencies,
$\freq(s,a) \defeq \occ(s)\, \pol(a \mid s)$. Everything becomes linear:

$$
\begin{align*}
\underset{\freq \ge 0}{\text{max}}\ & \sum_{s,a} \freq(s,a)\, \rew(s,a) \\
\text{s.t.} \quad
\sum_a \freq(s',a) &= \restart(s') + \disc \sum_{s,a} \freq(s,a)\, \trans(s' \mid s, a) \\
& \qquad \forall s'
\end{align*}
$$

We can recover the original variables from a solution:
$\occ(s) = \sum_a \freq(s,a)$ and $\pol(a \mid s) = \freq(s,a)/\occ(s).$
The sum-to-one constraint on $\pol$ is automatic.<a href="test_value_functions.py#test_lp_multipliers_are_optimal_values" title="test_lp_multipliers_are_optimal_values" class="verified" target="_blank">✓</a>

This is a new Lagrangian, for a new (and convex) problem, but its constraints
are the same balance equations, written in terms of $\freq$, so their
multipliers mean the same thing as before. It has two kinds of multipliers:
$\mult(s')$ for the balance equations and $\slack(s,a) \ge 0$ for the
nonnegativity constraints,

$$
\begin{align*}
& \Lag(\freq, \bmult, \slack) \defeq \sum_{s,a} \freq(s,a)\, \rew(s,a) \\
& \quad + \sum_{s'} \mult(s') \Big( \restart(s') + \disc \sum_{s,a} \freq(s,a)\, \trans(s' \mid s, a) \\
& \qquad\qquad - \sum_a \freq(s',a) \Big) \\
& \quad + \sum_{s,a} \slack(s,a)\, \freq(s,a)
\end{align*}
$$

Setting $\partial_{\freq(s,a)} \Lag = 0$ and solving for the slack gives<a href="test_value_functions.py#test_lp_lagrangian_gives_the_dual" title="test_lp_lagrangian_gives_the_dual" class="verified" target="_blank">✓</a>

$$
\slack(s,a) = \mult(s) - \qval_{\bmult}(s,a)
$$

Since $\Lag$ is linear in $\freq$, its maximum over $\freq$ is finite only when
this coefficient is zero, and then every $\freq$ term cancels, leaving
$\Lag = \sum_s \restart(s)\, \mult(s)$: the dual objective.<a href="test_value_functions.py#test_lp_lagrangian_gives_the_dual" title="test_lp_lagrangian_gives_the_dual" class="verified" target="_blank">✓</a>
The requirement that $\slack \ge 0$ turns this into a family of inequalities,
which are precisely the constraints of the dual linear program,

$$
\begin{align*}
\underset{\bmult}{\text{min}}\ & \sum_{s} \restart(s)\, \mult(s) \\
\text{s.t.} \quad
\mult(s) &\ge \qval_{\bmult}(s,a) \quad \forall s, a
\end{align*}
$$

Here's the punchline. Write $\bval^*$ and $\qval^*$ for the optimal value and
action-value functions: the largest $\bval_\pol$ and $\qval_\pol$ over all policies.

<div class="theorem" markdown="1">

**Proposition:** Suppose $\init(s) > 0$ for every state. Then the dual linear
program has the unique solution $\bmult^* = \bval^*$, the optimal value
function.<a href="test_value_functions.py#test_lp_multipliers_are_optimal_values" title="test_lp_multipliers_are_optimal_values" class="verified" target="_blank">✓</a> Moreover, at the optimum,

* the slack is the negated optimal advantage, $\slack^*(s,a) = \val^*(s) - \qval^*(s,a) \ge 0$;
* complementary slackness, $\freq^*(s,a)\, \slack^*(s,a) = 0$, says that an
  optimal policy only takes actions with zero advantage, i.e., it is greedy
  with respect to $\qval^*$, and then the constraints that hold with equality give
  the Bellman optimality equation, $\val^*(s) = \max_a \qval^*(s,a)$;
* there is no duality gap: $\ret^* = \ret_{\pol^*} = \sum_s \restart(s)\, \val^*(s)$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

The proof needs one fact from dynamic programming: the Bellman optimality
equation, $\val^*(s) = \max_a \qval^*(s,a)$, has a unique solution $\bval^*$, and a
policy $\pol^*$ that is greedy with respect to $\qval^*$ has $\bval_{\pol^*} =
\bval^*$ ([Puterman, 1994](https://doi.org/10.1002/9780470316887), Chapter 6). The rest is linear
programming duality.<a href="test_value_functions.py#test_lp_duality_proof" title="test_lp_duality_proof" class="verified" target="_blank">✓</a>

*Dual feasibility.* $\val^*(s) = \max_a \qval^*(s,a) \ge \qval^*(s,a)$ for every $s$ and
$a$, so $\bmult = \bval^*$ satisfies every dual constraint, with
slack $\slack^*(s,a) = \val^*(s) - \qval^*(s,a) \ge 0$.

*No duality gap.* $\freq^*(s,a) = \occ_{\pol^*}(s)\, \pol^*(a \mid s)$ is primal
feasible, because $\bocc_{\pol^*}$ satisfies the balance equations (the
forward pass). Its objective is $\ret_{\pol^*} = \brestart^\top \bval_{\pol^*} =
\brestart^\top \bval^*$, which is the dual objective at $\bval^*$. By weak
duality, every primal objective is at most every dual objective, so both are
optimal and there is no gap.

*Uniqueness.* Complementary slackness holds between any primal optimum and any
dual optimum. Since $\bocc_{\pol^*} \ge \brestart > 0$, $\freq^*$ is positive
on the action that $\pol^*$ takes in every state, so any dual optimum
$\bmult$ satisfies that action's constraint with equality:
$\bmult = \brew_{\pol^*} + \disc \bTrans_{\pol^*} \bmult$. That's the
backward pass for $\pol^*$, and its unique solution is $\bval_{\pol^*} =
\bval^*$.

The remaining claims are the KKT conditions:<a href="test_value_functions.py#test_kkt_at_optimum" title="test_kkt_at_optimum" class="verified" target="_blank">✓</a>
stationarity gave us $\slack^*(s,a) = \val^*(s) - \qval^*(s,a)$, and complementary slackness says that
$\freq^*(s,a) > 0$ only where $\qval^*(s,a) = \val^*(s)$.
<span class="qed">$\blacksquare$</span>

</details>

</div>

<details class="derivation" markdown="1">
<summary>Aside: what if p₀ misses some states?</summary>

If some states have $\init(s) = 0$, the optimal value function is still unique,
and it still solves the dual program, but the dual program can have other
solutions. The uniqueness step pins $\bmult$ down only where
$\occ_{\pol^*}(s) > 0$: every dual optimum equals $\bval^*$ on the states that
$\init$ reaches by taking optimal actions, and elsewhere it can be anything
feasible.<a href="test_value_functions.py#test_dual_lp_without_full_support" title="test_dual_lp_without_full_support" class="verified" target="_blank">✓</a>

</details>

**A picture.** With two states, every candidate value function is a point in
the plane, so we can see both programs at once. The figure below uses a
two-state, two-action MDP from [Dadashi et al. (2019)](https://arxiv.org/abs/1901.11524). The gray region is the
**value polytope**: the set of $\bval_\pol$ over all stochastic policies $\pol$.
The blue region is the dual feasible set: the multipliers $\bmult$ that satisfy every dual constraint.
Each of the four lines is one dual constraint, labeled by its state-action
pair.

The two regions touch at exactly one point, the star, $\bval^*$. Every value
function is below it and every feasible multiplier is above it, which is weak
duality in coordinates: $\ret_\pol = \brestart^\top \bval_\pol \le \brestart^\top \bval^* \le \brestart^\top
\bmult$.<a href="test_value_functions.py#test_value_polytope_and_dual_region" title="test_value_polytope_and_dual_region" class="verified" target="_blank">✓</a>
The dotted line is the level set $\brestart^\top \bmult = \ret^*$: it supports both
regions at $\bval^*$, and that is strong duality. The two regions also share their
walls: a policy that always plays $a$ in state $s$
has its value function on the line where the dual constraint for $(s, a)$
holds with equality: the constraint is tight because $\val_\pol(s) = \qval_\pol(s,a)$.
At $\bval^*$, the tight lines belong to the optimal actions and the
loose ones have slack $\slack^*(s,a) = \val^*(s) - \qval^*(s,a) > 0$, which is complementary slackness.

Hover over (or tap) a line to see its constraint and its edge of the polytope.
Move the sliders to change the policy, drag the diamond to move $\bmult$
around, or run policy iteration, which hops between corners of the polytope
until it reaches $\bval^*$.

<div id="vf-polytope"><img src="../figures/value-functions-polytope.png" alt="The value polytope and the dual feasible region of a two-state MDP" style="max-width:100%"></div>
<script src="../figures/polytope.js"></script>

<details class="derivation" markdown="1">
<summary>Aside: why isn't the value polytope convex?</summary>

In the figure, the gray region is not
convex, and [Dadashi et al. (2019)](https://arxiv.org/abs/1901.11524) note that value polytopes need not be. The
one-step lookahead explains why: it says which multipliers are value functions.

<div class="theorem" markdown="1">

**Proposition:** $\bmult = \bval_\pol$ for some policy $\pol$ if and only if,
for every state $s$,<a href="test_value_functions.py#test_value_polytope_is_not_convex" title="test_value_polytope_is_not_convex" class="verified" target="_blank">✓</a>
$$
\min_a \qval_{\bmult}(s,a) \le \mult(s) \le \max_a \qval_{\bmult}(s,a).
$$

<details class="derivation" markdown="1">
<summary>Proof</summary>

If $\bmult = \bval_\pol$, the backward pass says
$\mult(s) = \sum_a \pol(a \mid s)\, \qval_{\bmult}(s,a)$, an average of $\qval_{\bmult}(s, \cdot)$,
so it lies between the smallest and the largest. Conversely, if $\mult(s)$ lies between
them, some mixture $\pol(\cdot \mid s)$ of the worst and the best action has
$\sum_a \pol(a \mid s)\, \qval_{\bmult}(s,a) = \mult(s)$. Doing this in every state gives
$\bmult = \brew_\pol + \disc \bTrans_\pol \bmult$, whose only solution is
$\bval_\pol$. <span class="qed">$\blacksquare$</span>

</details>

</div>

Compare this with dual feasibility, $\mult(s) \ge \qval_{\bmult}(s,a)$ for
*every* action. Each constraint is a half-space, and the dual feasible set is their
intersection, so it is convex. The polytope's upper bound,
$\mult(s) \le \max_a \qval_{\bmult}(s,a)$, asks only that $\mult(s) \le \qval_{\bmult}(s,a)$
for *some* action, which is a union of half-spaces, and a union of half-spaces
needn't be convex. The lower bound is a union too. The two sets meet where
$\mult(s) = \max_a \qval_{\bmult}(s,a)$ in every state, which is the Bellman optimality
equation, so they meet only at $\bval^*$.

Isn't non-convexity what Manne's trick was for? It is, but only for one start
distribution. For a fixed $\brestart$, the state–action frequencies $\freq$ form a convex
polytope (the linear program's feasible set), so the returns
$\ret_\pol = \brestart^\top \bval_\pol$, its image under a linear map, form an interval. The
vector $\bval_\pol$ asks for more: $\val_\pol(s)$ is the return from starting in $s$,
so it needs an occupancy measure for each start state, all with the same policy.
Averaging the occupancy measures of two policies $\pol_1$ and $\pol_2$ gives the
occupancy measure of the policy $\pol(a \mid s') = \freq(s',a)/\occ(s')$, which mixes
$\pol_1$ and $\pol_2$ in state $s'$ with weights $\occ_{\pol_1}(s')$ and
$\occ_{\pol_2}(s')$. Those weights depend on where you start, so the averages for
different start states are generally different policies, and no single policy has the
averaged values.<a href="test_value_functions.py#test_value_polytope_is_not_convex" title="test_value_polytope_is_not_convex" class="verified" target="_blank">✓</a>

</details>

So the optimal value function is also the multiplier on the balance
constraints: the marginal value of probability in each state.<a href="test_value_functions.py#test_optimal_value_is_marginal_value" title="test_optimal_value_is_marginal_value" class="verified" target="_blank">✓</a><footnote>This is the [envelope theorem](https://en.wikipedia.org/wiki/Envelope_theorem): the derivative of an optimal value with respect to the problem's data is the multiplier on the constraint that data appears in. Here it holds exactly,
because $\bval^*$ solves the dual for every $\brestart > 0$: the dual constraints say
$\bmult \ge \Bellman\bmult$, where $\Bellman$ is the Bellman optimality operator (the right
side of the Bellman optimality equation, with $\bmult$ in place of $\bval^*$), and
$\Bellman$ is monotone and a $\disc$-contraction with fixed point $\bval^*$, so every
feasible $\bmult$ satisfies $\bmult \ge \Bellman\bmult \ge \Bellman^2\bmult \ge \cdots \to \bval^*$.
So $\bval^*$ is the least element of the dual feasible set, every $\brestart > 0$ picks
it out, and $\ret^* = \brestart^\top \bval^*$ is linear in $\brestart$. (The same policy is
optimal from every start distribution, too.)<a href="test_value_functions.py#test_least_element" title="test_least_element" class="verified" target="_blank">✓</a></footnote> The Bellman
optimality equation, in turn, is dual feasibility plus complementary
slackness.


## Algorithms Are Strategies for the Lagrangian

The optimality conditions say what each block of variables must satisfy at
the optimum. An algorithm is a strategy for getting there: which conditions it
solves exactly, which it solves only approximately, and in what order. Policy
iteration solves each block exactly in turn, actor–critic methods solve the
backward pass inexactly, and saddle-point methods move all the variables of
the linear program at once.

### Policy Iteration Is Block-Coordinate Ascent

Policy iteration takes block-coordinate steps that solve exactly for the
intermediate variables, then for the multipliers, and then for the policy:

1. Solve $\partial_{\bmult} \Lag = 0$ for $\bocc$: $\bocc = \bocc_\pol$.
2. Solve $\partial_{\bocc} \Lag = 0$ for $\bmult$: $\bmult = \bval_\pol$ (policy evaluation).
3. Maximize $\Lag$ over policies with $\bocc$ and $\bmult$ held fixed.
   $\Lag$ is linear in $\pol(\cdot \mid s)$ with coefficients
   $\occ(s)\, \qval_\pol(s,a)$, so the maximizer puts all its mass on $\arg\max_a
   \qval_\pol(s,a)$ (policy improvement).

Scaling by $\occ(s) \ge 0$ doesn't change which action wins step 3
(where $\occ(s) = 0$, every action ties, and the greedy one is as good as any), so
policy iteration can skip step 1 entirely.<a href="test_value_functions.py#test_policy_iteration_skips_the_occupancy" title="test_policy_iteration_skips_the_occupancy" class="verified" target="_blank">✓</a> That's why you never see occupancy
measures in policy iteration: they're there, but their only job is to scale
the gradient, and greedy steps don't care about scale. The steps reach the
optimum of the linear program, and $\ret_\pol$ never decreases along the way (that's
the policy improvement theorem).<a href="test_value_functions.py#test_policy_iteration_is_block_coordinate" title="test_policy_iteration_is_block_coordinate" class="verified" target="_blank">✓</a>

### Actor–Critic Methods Solve the Backward Pass Inexactly

Policy *gradient* methods make the same two solves, then take a gradient step
on the policy instead of maximizing. Actor–critic methods relax the second
solve. A **critic** keeps an estimate $\bmult$ of the multipliers
and improves it incrementally (e.g., by temporal-difference learning), and an
**actor** steps along the partial derivative, with the critic's one-step lookahead
in place of $\qval_\pol$,

$$
\frac{\partial \Lag}{\partial \pol(a \mid s)} = \occ_\pol(s)\, \qval_{\bmult}(s,a)
$$

How wrong is this step when the critic is wrong? The total derivative already
told us: the error is the indirect effect, and its coefficient is
$\partial_{\bocc} \Lag = \brew_\pol + \disc \bTrans_\pol
\bmult - \bmult$, which is the critic's **expected
temporal-difference error**. Call it $\btd$. The other factor of the indirect effect is

$$
\frac{\mathrm{d}\occ_\pol(s'')}{\mathrm{d}\pol(a \mid s)} = \disc\, \occ_\pol(s) \sum_{s'} \trans(s' \mid s,a)\, \sr_\pol(s', s'')
$$

since extra probability on $a$ in $s$ sends mass to each $s'$, and the successor
representation carries it on from there.<a href="test_value_functions.py#test_occupancy_derivative" title="test_occupancy_derivative" class="verified" target="_blank">✓</a>

<div class="theorem" markdown="1">

**Proposition (critic bias):** For any policy $\pol$ and any multipliers
$\bmult$,<a href="test_value_functions.py#test_actor_critic_bias" title="test_actor_critic_bias" class="verified" target="_blank">✓</a>

$$
\begin{align*}
& \frac{\mathrm{d} \ret_\pol}{\mathrm{d} \pol(a \mid s)} - \occ_\pol(s)\, \qval_{\bmult}(s,a) \\
& \qquad = \disc\, \occ_\pol(s) \sum_{s'} \trans(s' \mid s,a)\, (\bsr_\pol \btd)(s')
\end{align*}
$$

where $\bsr_\pol \btd = \bval_\pol - \bmult$.

<details class="derivation" markdown="1">
<summary>Proof</summary>

$\bsr_\pol \btd = \bsr_\pol \big(\brew_\pol - (\bI -
\disc \bTrans_\pol) \bmult\big) = \bval_\pol -
\bmult$. By the policy gradient theorem, the left side is
$\occ_\pol(s) \big(\qval_\pol(s,a) - \qval_{\bmult}(s,a)\big)$, and
$\qval_\pol(s,a) - \qval_{\bmult}(s,a) = \disc \sum_{s'} \trans(s' \mid s,a)
\big(\val_\pol(s') - \mult(s')\big)$.
<span class="qed">$\blacksquare$</span>

</details>

</div>

The critic's temporal-difference errors reach the actor through the successor
representation, so an error in one state biases the policy in every state that
leads to it. The bias vanishes when the critic has solved the backward
pass, $\btd = \bzero$ (though not only then: errors in states that no transition
enters never reach the actor).<a href="test_value_functions.py#test_bias_can_vanish_with_td_errors" title="test_bias_can_vanish_with_td_errors" class="verified" target="_blank">✓</a>

**Two timescales.** This gives a reason why actor–critic methods run the critic
on a faster timescale than the actor ([Konda and Tsitsiklis, 2000](https://papers.nips.cc/paper_files/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html)).
At $\bocc = \bocc_\pol$, the constraint term is zero,
so $\Lag$ doesn't depend on $\bmult$ at all. The critic
isn't optimizing anything; it's solving the stationarity condition
$\partial_{\bocc} \Lag = 0$, and once that holds, the actor's step is the
gradient of $\ret_\pol$. A slow actor sees a critic that has
nearly caught up with the current policy. Each exact sweep of the backward
pass, $\bmult \leftarrow \brew_\pol + \disc \bTrans_\pol
\bmult$, shrinks $\bval_\pol - \bmult$ by a
factor of $\disc$ (in the max norm), so after $K$ sweeps from
$\bmult_0$ the bias is at most $\disc^{K+1}\, \occ_\pol(s)\,
\lVert \bval_\pol - \bmult_0 \rVert_\infty$.<a href="test_value_functions.py#test_critic_sweeps" title="test_critic_sweeps" class="verified" target="_blank">✓</a>
Policy iteration is the limit $K = \infty$, with a greedy step for the actor.
This is a different algorithm from the saddle-point methods in
[Saddle-Point Methods for the Linear Program](#saddle-point-methods-for-the-linear-program), where the
critic plays against the actor on the linear program; here it solves an
equation for it.

<details class="derivation" markdown="1">
<summary>Aside: which critic errors matter?</summary>

With a parameterized policy $\pol_\param$, the
actor uses the critic's $\hat{\qval}$ only through

$$
\begin{align*}
& \sum_{s,a} \freq(s,a)\, \hat{\qval}(s,a)\, \frac{\mathrm{d} \log \pol_\param(a \mid s)}{\mathrm{d} \param}, \\
& \qquad \freq(s,a) \defeq \occ_\pol(s)\, \pol_\param(a \mid s)
\end{align*}
$$

an inner product of $\hat{\qval}$ with the score features $\mathrm{d} \log
\pol_\param(a \mid s) / \mathrm{d}\param$, weighted by the occupancy measure.
Any error $\qval_\pol - \hat{\qval}$ that is orthogonal to the scores under that
weighting is invisible to the actor. This is the parameterized version of the
[*Where's the advantage?*](#wheres-the-advantage) paragraph, where an error that was the same for
every action was invisible. So the critic only needs the projection of
$\qval_\pol$ onto the scores, and a critic built from the scores themselves,
$\hat{\qval} = \bweight^\top \mathrm{d} \log \pol_\param / \mathrm{d}\param$, fit to
$\qval_\pol$ by least squares weighted by $\freq$, gives the exact gradient even though
$\hat{\qval} \ne \qval_\pol$.<a href="test_value_functions.py#test_compatible_critic" title="test_compatible_critic" class="verified" target="_blank">✓</a> These are the **compatible features** of
[Sutton et al. (2000)](https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html),
and [Konda and Tsitsiklis (2000)](https://papers.nips.cc/paper_files/paper/1999/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) build their critics on this projection. Notice the
weighting: the critic's regression is weighted by the primal variable
$\freq$.

The critic's weights are useful in their own right. The least-squares
conditions say $\bFisher_\param\, \bweight = \mathrm{d}\ret_{\pol_\param}/\mathrm{d}\param$, where
$\bFisher_\param \defeq \sum_{s,a} \freq(s,a)\, \frac{\mathrm{d} \log \pol_\param(a \mid s)}{\mathrm{d}\param} \frac{\mathrm{d} \log \pol_\param(a \mid s)}{\mathrm{d}\param}^{\!\top}$
is the policy's Fisher information. So
$\bweight = \bFisher_\param^{-1}\, \mathrm{d}\ret_{\pol_\param}/\mathrm{d}\param$ is the
**natural gradient**, and an actor that steps along $\bweight$ gets it for
free, without forming $\bFisher_\param$
([Kakade, 2002](https://papers.nips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html)).<a href="test_value_functions.py#test_compatible_critic_weights_are_natural_gradient" title="test_compatible_critic_weights_are_natural_gradient" class="verified" target="_blank">✓</a>

</details>

### Saddle-Point Methods for the Linear Program

Nothing forces us to use the block-coordinate strategy. The
Lagrangian of the linear program is a saddle-point problem,
$\max_{\freq \ge 0} \min_{\bmult} \Lag(\freq, \bmult, 0)$, with $\freq \ge 0$ kept as a
constraint instead of getting multipliers $\slack$, and we can attack it
with any saddle-point method, e.g., gradient descent–ascent, extragradient, or
ADMM. This gives a game-theoretic view of actor–critic methods, in which a
"weighted actor" $\freq$ plays against a "dual critic" $\bmult$, with no
separate policy-evaluation phase. Dai et al.
([2018a](https://arxiv.org/abs/1712.10282), [2018b](https://arxiv.org/abs/1712.10285))
develop algorithms along these lines, and
[Nachum and Dai (2020)](https://arxiv.org/abs/2001.01866) survey the broader
family of duality-based methods for RL.

A word of caution: the naive versions of these saddle-point methods that I
tried converged far more slowly than policy iteration on small tabular
problems. The fix comes from the linear programming literature, and it's one
payoff of this view: once a problem has an optimization form, that
literature's tools apply. Restarted PDHG with a primal weight
([Chambolle and Pock, 2011](https://doi.org/10.1007/s10851-010-0251-1); [Applegate et al., 2021](https://arxiv.org/abs/2106.04756), [2023](https://doi.org/10.1007/s10107-022-01901-9))
takes a random 50-state MDP from little progress in 40,000 matrix–vector products
to $\lVert \bval - \bval^* \rVert_\infty < 10^{-8}$ in about 5,000.<a href="test_value_functions.py#test_restarted_pdhg" title="test_restarted_pdhg" class="verified" target="_blank">✓</a> Value
iteration needs about 200: it exploits a contraction that a generic LP method
knows nothing about, and exact policy evaluation is a really good
block-coordinate step when you can afford it.

<details class="derivation" markdown="1">
<summary>Aside: how to make PDHG work</summary>

Use the primal–dual hybrid gradient method (PDHG;
[Chambolle and Pock, 2011](https://doi.org/10.1007/s10851-010-0251-1)). It is
gradient descent–ascent with one change: the step on $\bmult$ is
taken at an extrapolated primal point, one step further along $\freq$'s last
move. Give it a step size tied to the norm of the constraint matrix. Restart it from its
running average, which gives linear convergence on linear programs
([Applegate et al., 2023](https://doi.org/10.1007/s10107-022-01901-9)). Add a
**primal weight** that balances the primal and dual step sizes
([Applegate et al., 2021](https://arxiv.org/abs/2106.04756)), here
$1/(1-\disc)$. That choice makes sense: $\bval^*$ has entries of size
$\lVert \rew \rVert/(1-\disc)$, while the primal variables sum to one,
$\sum_{s,a} \freq(s,a) = 1$.<a href="test_value_functions.py#test_restarted_pdhg" title="test_restarted_pdhg" class="verified" target="_blank">✓</a>
(The naive and improved solvers are side by side in
[saddle_lp.py](https://github.com/timvieira/value-functions-are-lagrange-multipliers/blob/main/saddle_lp.py).)

</details>


<div id="vf-generalizations"></div>
## Generalizations

**Average reward.** For the average reward criterion, drop $\disc$ and $\brestart$
from the balance equations. Now the balance equations no longer pin down the
total mass, so we have to add the constraint $\sum_{s,a} \freq(s,a) = 1$, and it
gets its own multiplier, $\gain$. For a unichain MDP (one where every policy has a single recurrent class), at the
optimum $\gain^*$ is the optimal average reward, and the balance multipliers
$\bias^*$, which are unique only up to an added constant, satisfy the average-reward Bellman
equation,<a href="test_value_functions.py#test_average_reward_multiplier_is_gain" title="test_average_reward_multiplier_is_gain" class="verified" target="_blank">✓</a>

$$
\gain^* + \bias^*(s) = \max_a \left( \rew(s,a) + \sum_{s'} \trans(s' \mid s,a)\, \bias^*(s') \right)
$$

I always found the extra $\gain$ in the average-reward Bellman equation a bit
mysterious. It's just the multiplier on the normalization constraint that the
discounted case gets for free.

In fact, the discounted objective is itself an average reward: $\ret_\pol$ is the
long-run average reward per step of the restart process from earlier, and the
discounted balance equations are its stationarity
conditions.<a href="test_value_functions.py#test_occupancy_is_restart_stationary" title="test_occupancy_is_restart_stationary" class="verified" target="_blank">✓</a>

**Entropy regularization.** Add $\temp$ times the policy's entropy, weighted by
the occupancy measure, to the objective: $-\temp \sum_{s,a} \freq(s,a) \log
\pol(a \mid s)$, which is concave in $\freq$.<a href="test_value_functions.py#test_entropy_term_is_concave" title="test_entropy_term_is_concave" class="verified" target="_blank">✓</a> The same derivation goes through
with one extra term. Setting
$\partial_{\freq(s,a)} \Lag = 0$ gives $\temp \log \pol(a \mid s) = \qval_{\bmult}(s,a) -
\mult(s)$, so the policy is a softmax of $\qval_{\bmult}/\temp$, and its normalization forces
$\mult(s) = \temp \log \sum_a \exp\left( \qval_{\bmult}(s,a) / \temp \right)$, the "soft"
Bellman equation.<a href="test_value_functions.py#test_entropy_regularized" title="test_entropy_regularized" class="verified" target="_blank">✓</a>
[Neu, Jonsson, and Gómez (2017)](https://arxiv.org/abs/1705.07798) work out the
general version of this story.

**Constrained MDPs.** Once we know the recipe, constraints on other expected
quantities, such as a budget on the expected cost
([Altman, 1999](https://doi.org/10.1201/9781315140223)), are mechanical: add each
constraint to the program, and it gets its own multiplier. That multiplier is
again a sensitivity, here how much the optimal return changes per unit of
budget.<a href="test_value_functions.py#test_constrained_mdp_multipliers" title="test_constrained_mdp_multipliers" class="verified" target="_blank">✓</a> Each output of the program gets
its own backward pass, so there is a value function for the costs as well as for
the rewards, and the analogue of the policy gradient theorem combines their
action values, weighted by the multipliers.<a href="test_value_functions.py#test_constrained_policy_gradient" title="test_constrained_policy_gradient" class="verified" target="_blank">✓</a>
The algorithms split along the same lines as before: some keep value functions
as critics, and others work on the linear program directly and never form them.

**Other dynamic programs.** The program-and-backprop half of this post isn't
specific to reinforcement learning. Any dynamic program that computes a total over paths has a
"value function," and it's what backpropagation computes when you run it on the
program that computes the total.
For example, the backward algorithm for HMMs and the outside algorithm for
grammars are backprop applied to the forward and inside algorithms
([Eisner, 2016](https://www.cs.jhu.edu/~jason/papers/eisner.spnlp16.pdf)).

**Function approximation.** Restricting the multipliers to a linear family,
$\bmult = \bFeat \bweight$, gives the approximate linear programming approach to
dynamic programming
([de Farias and Van Roy, 2003](https://doi.org/10.1287/opre.51.6.850.24925)).
More generally, a learned critic is a learned *approximation of the
multipliers*. Gradient TD is a concrete case: its auxiliary weight vector is the
dual variable of a saddle-point problem
([Liu et al., 2015](https://auai.org/uai2015/proceedings/papers/38.pdf)).<a href="test_value_functions.py#test_gradient_td_auxiliary_is_dual_variable" title="test_gradient_td_auxiliary_is_dual_variable" class="verified" target="_blank">✓</a> The analogy also runs in the other direction: approximating
backprop's intermediate gradients with a learned function is what "synthetic
gradients" do
([Jaderberg et al., 2017](https://arxiv.org/abs/1608.05343)), and the critic-bias
Proposition carries over to them. In any program, using approximate multipliers in
place of the backward pass biases the gradient by exactly the indirect effect, the
residual of the backward-pass equation times how the intermediate variables depend
on the parameters, the same way the TD error reaches the actor.<a href="test_value_functions.py#test_learned_adjoints_bias_the_gradient" title="test_learned_adjoints_bias_the_gradient" class="verified" target="_blank">✓</a>


## Summary

The value function does not have to be introduced as a definition.

* It's a vector of Lagrange multipliers, one for each balance equation in a
  program for the return where the occupancy measure is an intermediate
  variable. The Bellman equation is the condition $\partial_{\bocc} \Lag = 0$,
  and policy evaluation is the backward pass.

* As a multiplier, $\val_\pol(s)$ is a derivative, $\mathrm{d}\ret_\pol / \mathrm{d}\restart(s)$:
  how much the return changes when extra probability mass shows up in state
  $s$. So backprop through the program for $\ret_\pol$ computes the value
  function, and the policy gradient theorem is the Lagrangian's partial
  derivative with respect to the policy.

* The optimal value function is the solution of the dual linear program, and at
  the optimum the advantage is the (negated) dual slack. In a picture, the value polytope
  and the dual feasible region meet only at $\bval^*$.

* Algorithms are strategies for the Lagrangian: policy iteration solves each
  block exactly, actor–critic methods solve the backward pass inexactly (the
  critic's error reaches the actor through $\bsr_\pol \btd$), and saddle-point
  methods such as restarted PDHG move all the blocks at once.

* The same approach extends to average reward, entropy regularization,
  constraints and function approximation.


## Further Reading

The linear programming formulation of MDPs is old, and its dual is in every
operations research textbook. What I think is underappreciated is that the dual
variables are the *same* value functions that the rest of RL uses for
everything else.

> Alan S. Manne. (1960)
> [Linear Programming and Sequential Decisions](https://doi.org/10.1287/mnsc.6.3.259). *Management Science*, 6(3), 259–267.

> Martin L. Puterman. (1994)
> [*Markov Decision Processes: Discrete Stochastic Dynamic Programming*](https://doi.org/10.1002/9780470316887). Wiley. Chapter 6.

[Wang et al. (2007)](https://ualberta.scholaris.ca/server/api/core/bitstreams/9cf100c3-9238-45ea-a1ff-adc56c551884/content) study the primal side of this story in depth, developing
dynamic programming algorithms that work with occupancy measures instead of
value functions.

> Tao Wang, Daniel Lizotte, Michael Bowling, and Dale Schuurmans. (2007)
> [Dual Representations for Dynamic Programming](https://ualberta.scholaris.ca/server/api/core/bitstreams/9cf100c3-9238-45ea-a1ff-adc56c551884/content). Technical Report TR07-10, University of Alberta.

The successor representation is from [Dayan (1993)](https://doi.org/10.1162/neco.1993.5.4.613), and successor features, which
use it to transfer a policy's values to new reward weights, are from [Barreto et al. (2017)](https://arxiv.org/abs/1606.05312).

> Peter Dayan. (1993)
> [Improving Generalization for Temporal Difference Learning: The Successor Representation](https://doi.org/10.1162/neco.1993.5.4.613). *Neural Computation*, 5(4), 613–624.

> André Barreto, Will Dabney, Rémi Munos, Jonathan J. Hunt, Tom Schaul, Hado van Hasselt, and David Silver. (2017)
> [Successor Features for Transfer in Reinforcement Learning](https://arxiv.org/abs/1606.05312). *NeurIPS*.

The value polytope in the figure, and the fact that its walls are made of
line segments, are from [Dadashi et al. (2019)](https://arxiv.org/abs/1901.11524).

> Robert Dadashi, Adrien Ali Taïga, Nicolas Le Roux, Dale Schuurmans, and Marc G. Bellemare. (2019)
> [The Value Function Polytope in Reinforcement Learning](https://arxiv.org/abs/1901.11524). *ICML*.

Several RL algorithms turn out to be optimization methods in disguise, and the
connection has paid off. Gradient TD's auxiliary weight vector is the dual
variable of a convex–concave saddle-point problem, which gave the first
finite-sample bounds for the family and new, faster variants ([Liu et al., 2015](https://auai.org/uai2015/proceedings/papers/38.pdf)).
Policy iteration is the exact semismooth Newton method on the Bellman equation,
with local quadratic convergence ([Gargiani et al., 2022](https://arxiv.org/abs/2203.08678)). The compatible critic's weights
are the natural policy gradient, which moves toward the greedy action that one
step of policy iteration would choose ([Kakade, 2002](https://papers.nips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html)). And SBEED smooths the Bellman optimality equation into a primal–dual
problem with convergence guarantees under nonlinear function approximation
([Dai et al., 2018b](https://arxiv.org/abs/1712.10285)).

> Bo Liu, Ji Liu, Mohammad Ghavamzadeh, Sridhar Mahadevan, and Marek Petrik. (2015)
> [Finite-Sample Analysis of Proximal Gradient TD Algorithms](https://auai.org/uai2015/proceedings/papers/38.pdf). *UAI*.

> Matilde Gargiani, Andrea Zanelli, Dominic Liao-McPherson, Tyler Summers, and John Lygeros. (2022)
> [Dynamic Programming Through the Lens of Semismooth Newton-Type Methods](https://arxiv.org/abs/2203.08678). *IEEE Control Systems Letters*, 6, 2996–3001.

> Sham M. Kakade. (2002)
> [A Natural Policy Gradient](https://papers.nips.cc/paper_files/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html). *NeurIPS*.

> Bo Dai, Albert Shaw, Lihong Li, Lin Xiao, Niao He, Zhen Liu, Jianshu Chen, and Le Song. (2018b)
> [SBEED: Convergent Reinforcement Learning with Nonlinear Function Approximation](https://arxiv.org/abs/1712.10285). *ICML*.

In continuous-time optimal control, the analogous story is Pontryagin's
maximum principle, where the multipliers are called *costates*. Ben Recht has a
great post on the connection to backprop.

> Ben Recht. (2016)
> [Mates of Costate](https://archives.argmin.net/2016/05/18/mates-of-costate/).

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

With it, the policy gradient theorem is a short check: the partial derivative of
$\Lag$ with respect to $\pol$, taken at the solutions of the forward and backward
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
