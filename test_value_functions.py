"""
Numerical checks for "Value Functions Are Not Just Expected Returns."

Each test checks one claim in the post, and the check marks in the post link here.  Run with

    python test_value_functions.py        # or: pytest test_value_functions.py

Requires numpy and scipy (scipy >= 1.7 for the LP duals from HiGHS); the backprop check also
needs PyTorch, and is skipped without it.

Contents:
  MDP           a random finite MDP, with
                  the program and its Lagrangian:  b, δ_π, J, constraint, L, grad_L
                  values:  v_π, q(λ), q_π, v_star, q_star, slack(λ)
                  the linear programs:  lp (discounted or average reward), dual_lp
  fd_grad       central finite differences, used to check every derivative
  greedy        the deterministic policy that is greedy in q
  the tests, in the order of the post's sections:
                  Value Functions by the Method of Lagrange Multipliers
                  The Optimal Value Function Is the Optimal Multiplier
                  Algorithms Are Strategies for the Lagrangian
                  Generalizations

The class MDP follows the post's notation:
  bare symbols are free variables:   π[s,a] = π(a|s),  δ[s],  λ[s],  J(π, δ) = δᵀ r_π
  a subscript π marks what the policy determines:  r_π, P_π, δ_π, v_π, q_π, J_π = J(π, δ_π)
  a star marks the optimum:  v_star, q_star
  b = (1-γ) p0 is the restart mass, and the arrays are p[s,a,s'] = p(s'|s,a) and r[s,a]
"""
import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.special import logsumexp, softmax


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

    def v_star(self, tol=1e-13):
        "Value iteration."
        v = np.zeros(self.S)
        while True:
            v, v_old = self.q(v).max(axis=1), v
            if np.abs(v - v_old).max() < tol: return v

    def q_star(self): return self.q(self.v_star())

    def slack(self, λ):
        "Slack of the dual LP's constraints, η(s,a) = λ(s) - q(s,a).  λ is feasible iff η >= 0."
        return λ[:, None] - self.q(λ)

    # The linear programs

    def lp(self, average=False, b=None):
        """max_μ Σ μ r  s.t.  Σ_a μ(s',a) = b(s') + γ Σ_{s,a} μ(s,a) p(s'|s,a),  μ >= 0.
        With average=True: drop γ and b and add Σ μ = 1.  Returns μ, the multipliers of the
        equality constraints, and the multipliers η of μ >= 0.  b defaults to self.b."""
        S, A = self.S, self.A
        b = self.b if b is None else b
        γ, b = (1, np.zeros(S)) if average else (self.γ, b)
        A_eq = (self.I[:, :, None] - γ * self.p.transpose(2, 0, 1)).reshape(S, S * A)
        if average:
            A_eq, b = np.vstack([A_eq, np.ones(S * A)]), np.r_[b, 1]
        res = linprog(-self.r.ravel(), A_eq=A_eq, b_eq=b, bounds=(0, None), method='highs')
        assert res.success, res.message
        # HiGHS reports derivatives for the minimization of -J, so negate.
        return res.x.reshape(S, A), -res.eqlin.marginals, res.lower.marginals.reshape(S, A)

    def dual_lp(self):
        "min_λ bᵀλ  s.t.  λ(s) >= q(s,a) for every s, a."
        S, A = self.S, self.A
        A_ub = (self.γ * self.p - self.I[:, None, :]).reshape(S * A, S)
        res = linprog(self.b, A_ub=A_ub, b_ub=-self.r.ravel(), bounds=(None, None), method='highs')
        assert res.success, res.message
        return res.x


def fd_grad(f, x, eps=1e-6):
    "Central differences: the derivative of f (scalar or array) at the array x, shape f.shape + x.shape."
    g = np.zeros(np.shape(f(x)) + x.shape)
    for i in np.ndindex(x.shape):
        e = np.zeros_like(x); e[i] = eps
        g[(...,) + i] = (f(x + e) - f(x - e)) / (2 * eps)
    return g


def greedy(q):
    return np.eye(q.shape[1])[q.argmax(axis=1)]


# ----------------------------------------------------------------------------
# Value Functions by the Method of Lagrange Multipliers

def test_program_for_J():
    "The program for J in the post, verbatim, agrees with J_π and with bᵀ v_π."
    M = MDP()
    r, p, γ, p0 = M.r, M.p, M.γ, M.p0
    b = (1-γ) * p0                                 # restart mass
    I = np.eye(len(b))

    def J(π):                                      # arrays π[s,a], r[s,a], p[s,a,s']
        r_π = np.einsum('sa,sa->s', π, r)          # expected reward in each state
        P_π = np.einsum('sa,sat->st', π, p)        # one-step transition matrix
        δ = np.linalg.solve(I - γ * P_π.T, b)      # how often each state is visited
        return δ @ r_π                             # the average reward under δ

    for _ in range(10):
        π = M.policy()
        assert np.isclose(J(π), M.J(π))
        assert np.isclose(J(π), M.b @ M.v_π(π))


def test_occupancy_and_utility():
    "δ_π is a distribution, and J_π = δ_πᵀ r_π = bᵀ v_π."
    M = MDP()
    for _ in range(10):
        π = M.policy()
        δ = M.δ_π(π)
        assert np.all(δ >= 0) and np.isclose(δ.sum(), 1)
        assert np.isclose(M.J(π), M.b @ M.v_π(π))


def test_occupancy_is_restart_stationary():
    """δ_π is the stationary distribution of the chain that restarts from p0 with probability 1-γ
    and otherwise follows π and p, so J_π is that chain's long-run average reward per step."""
    M = MDP()
    π = M.policy()
    K = M.γ * M.P_π(π) + (1 - M.γ) * np.outer(np.ones(M.S), M.p0)  # K[s,s'] = Pr[s -> s']
    assert np.allclose(K.sum(axis=1), 1)
    δ = np.ones(M.S) / M.S
    for _ in range(2000):
        δ = δ @ K                                                     # power iteration
    assert np.allclose(δ, M.δ_π(π), atol=1e-12)
    assert np.isclose(δ @ M.r_π(π), M.J(π))

    # Simulate the restart chain.
    rng = np.random.default_rng(0)
    T, s, counts, total = 200_000, rng.choice(M.S, p=M.p0), np.zeros(M.S), 0.0
    cum, r_π = np.cumsum(K, axis=1), M.r_π(π)
    for u in rng.uniform(size=T):
        counts[s] += 1
        total += r_π[s]
        s = min(np.searchsorted(cum[s], u), M.S - 1)
    assert np.allclose(counts / T, M.δ_π(π), atol=0.01)
    assert np.isclose(total / T, M.J(π), atol=0.01)


def test_occupancy_series():
    "δ_π(s) = (1-γ) Σ_t γ^t Pr[s_t = s]."
    M = MDP()
    π = M.policy()
    δ, p_t = np.zeros(M.S), M.p0.copy()                # p_t = distribution of s_t
    for t in range(2000):
        δ += (1 - M.γ) * M.γ**t * p_t
        p_t = p_t @ M.P_π(π)
    assert np.allclose(δ, M.δ_π(π))


def test_occupancy_absorbing_reading():
    """If the episode instead ends with probability 1-γ (moving to an absorbing state), then δ_π(s)
    is (1-γ) times the expected number of visits to s before the end, but the stationary
    distribution of that chain puts all its mass on the absorbing state."""
    M = MDP()
    π, S, γ = M.policy(), M.S, M.γ
    K = np.zeros((S + 1, S + 1))
    K[:S, :S], K[:S, S], K[S, S] = γ * M.P_π(π), 1 - γ, 1
    visits = M.p0 @ np.linalg.inv(M.I - K[:S, :S])         # fundamental matrix of the chain
    assert np.allclose((1 - γ) * visits, M.δ_π(π))
    d = np.r_[M.p0, 0]
    for _ in range(2000):
        d = d @ K
    assert np.allclose(d, np.eye(S + 1)[S])


def test_lagrangian_gradients():
    "The partial derivatives of L match finite differences."
    M = MDP()
    π, δ, λ = M.policy(), M.rng.uniform(0, 1, M.S), M.rng.normal(size=M.S)
    dπ, dδ, dλ = M.grad_L(π, δ, λ)
    assert np.allclose(dπ, fd_grad(lambda x: M.L(x, δ, λ), π), atol=1e-8)
    assert np.allclose(dδ, fd_grad(lambda x: M.L(π, x, λ), δ), atol=1e-8)
    assert np.allclose(dλ, fd_grad(lambda x: M.L(π, δ, x), λ), atol=1e-8)


def test_forward_pass_is_occupancy():
    "∂_λ L = 0  <=>  δ = δ_π."
    M = MDP()
    π, λ = M.policy(), M.rng.normal(size=M.S)
    assert np.allclose(M.grad_L(π, M.δ_π(π), λ)[2], 0)
    assert np.abs(M.grad_L(π, M.rng.uniform(0, 1, M.S), λ)[2]).max() > 1e-3


def test_backward_pass_is_policy_evaluation():
    """∂_δ L = 0  <=>  λ = v_π, whatever δ is, and v_π(s) is the expected discounted return
    from s: λ_π = v_π."""
    M = MDP()
    π = M.policy()
    assert np.allclose(M.grad_L(π, M.rng.uniform(0, 1, M.S), M.v_π(π))[1], 0)
    v, x = np.zeros(M.S), M.r_π(π)                         # x = E[r_t | s_0 = s]
    for t in range(2000):
        v += M.γ**t * x
        x = M.P_π(π) @ x
    assert np.allclose(v, M.v_π(π))


def test_vector_form():
    """L(π, δ, λ) = δᵀ r_π + (bᵀ + γ δᵀ P_π - δᵀ) λ.  Both passes use (I - γ P_π)⁻¹, from the left
    and from the right, and they are the two ways to group J_π = bᵀ (I - γ P_π)⁻¹ r_π."""
    M = MDP()
    π = M.policy()
    P, r, b, γ = M.P_π(π), M.r_π(π), M.b, M.γ
    δ, λ = M.rng.uniform(0, 1, M.S), M.rng.normal(size=M.S)
    assert np.isclose(M.L(π, δ, λ), δ @ r + (b + γ * δ @ P - δ) @ λ)
    G = np.linalg.inv(M.I - γ * P)
    assert np.allclose(b @ G, M.δ_π(π))                    # forward:  δ_πᵀ = bᵀ G
    assert np.allclose(G @ r, M.v_π(π))                    # backward: v_π = G r_π
    assert np.isclose((b @ G) @ r, M.J(π))                 # group left:  δ_πᵀ r_π
    assert np.isclose(b @ (G @ r), M.J(π))                 # group right: bᵀ v_π


def test_evaluation_in_unvisited_states():
    """The backward pass doesn't involve δ, so it evaluates the policy in states it never visits:
    here no transition enters state 0 and p0(0) = 0, so δ_π(0) = 0, yet λ(0) from ∂_δ L = 0 is
    still the expected discounted reward from state 0 (summed as a series, independently)."""
    M = MDP()
    M.p[:, :, 0] = 0; M.p /= M.p.sum(axis=2, keepdims=True)
    M.p0[0] = 0; M.p0 /= M.p0.sum()
    π = M.policy()
    assert np.isclose(M.δ_π(π)[0], 0)
    λ = np.linalg.solve(M.I - M.γ * M.P_π(π), M.r_π(π))     # ∂_δ L = r_π + γ P_π λ - λ = 0
    assert np.allclose(M.grad_L(π, M.rng.uniform(0, 1, M.S), λ)[1], 0)   # for any δ
    P, r, x = M.P_π(π), M.r_π(π), M.I[0]
    series = 0
    for t in range(2000): series += M.γ**t * x @ r; x = x @ P
    assert np.isclose(λ[0], series)


def test_policy_gradient_theorem():
    "dJ_π/dπ(a|s) = ∂L/∂π(a|s) at δ = δ_π, λ = v_π, which is δ_π(s) q_π(s,a)."
    M = MDP()
    π = M.policy()
    dπ = M.grad_L(π, M.δ_π(π), M.v_π(π))[0]
    assert np.allclose(dπ, M.δ_π(π)[:, None] * M.q_π(π))
    assert np.allclose(dπ, fd_grad(M.J, π), atol=1e-8)


def test_return_is_lagrangian_for_any_multipliers():
    "J_π = L(π, δ_π, λ) for any λ."
    M = MDP()
    π = M.policy()
    for _ in range(10):
        assert np.isclose(M.J(π), M.L(π, M.δ_π(π), M.rng.normal(size=M.S)))


def test_total_derivative_is_direct_plus_indirect():
    """For any λ, dJ_π/dπ(a|s) = ∂L/∂π(a|s) + Σ_s'' ∂L/∂δ(s'') dδ_π(s'')/dπ(a|s).  The indirect
    effect (second term) is nonzero in general and vanishes at λ = v_π."""
    M = MDP()
    π = M.policy()
    δ = M.δ_π(π)
    total = fd_grad(M.J, π)
    dδ = fd_grad(M.δ_π, π)                                 # dδ[s'',s,a] = dδ_π(s'')/dπ(a|s)
    for λ, indirect_vanishes in [(M.rng.normal(size=M.S), False), (M.v_π(π), True)]:
        dπ, dδL, _ = M.grad_L(π, δ, λ)
        indirect = np.einsum('t,tsa->sa', dδL, dδ)
        assert np.allclose(total, dπ + indirect, atol=1e-7)
        assert np.allclose(indirect, 0, atol=1e-7) == indirect_vanishes


def test_parameterized_policy_gradient():
    """For π = π_θ:  dJ/dθ = Σ_{s,a} δ_π(s) q_π(s,a) dπ_θ(a|s)/dθ
                            = E_{s~δ_π, a~π}[q_π(s,a) d log π_θ(a|s)/dθ].
    Here π_θ is log-linear in random features, with fewer parameters than state-action pairs."""
    M = MDP()
    φ = M.rng.normal(size=(M.S, M.A, 5))
    π_θ = lambda θ: softmax(φ @ θ, axis=1)
    θ = M.rng.normal(size=5)
    π = π_θ(θ)
    w = M.δ_π(π)[:, None] * M.q_π(π)
    total = fd_grad(lambda t: M.J(π_θ(t)), θ)
    assert np.allclose(total, np.einsum('sa,sak->k', w, fd_grad(π_θ, θ)), atol=1e-8)
    assert np.allclose(total, np.einsum('sa,sak->k', w * π, fd_grad(lambda t: np.log(π_θ(t)), θ)),
                       atol=1e-8)


def test_softmax_policy_gradient():
    """For a log-linear policy π_θ(a|s) ∝ exp(θᵀφ(s,a)):
        dJ/dθ = Σ_{s,a} δ_π(s) π(a|s) (q_π(s,a) - v_π(s)) φ(s,a).
    One-hot features give the tabular softmax, dJ/dθ(s,a) = δ_π(s) π(a|s) (q_π(s,a) - v_π(s))."""
    M = MDP()
    one_hot = np.eye(M.S * M.A).reshape(M.S, M.A, -1)
    for φ in (M.rng.normal(size=(M.S, M.A, 3)), one_hot):
        π_θ = lambda θ: softmax(φ @ θ, axis=1)
        θ = M.rng.normal(size=φ.shape[2])
        π = π_θ(θ)
        weight = M.δ_π(π)[:, None] * π * (M.q_π(π) - M.v_π(π)[:, None])
        want = np.einsum('sa,sak->k', weight, φ)
        assert np.allclose(want, fd_grad(lambda t: M.J(π_θ(t)), θ), atol=1e-8)
    assert np.allclose(want, weight.ravel())             # one-hot: the gradient for θ(s,a) itself


def test_equivalent_constraint_gives_advantage():
    """Writing the balance constraint's left side as Σ_a δ(s) π(a|s) instead of δ(s) changes
    ∂L/∂π from δ q to δ (q - v).  The two differ by δ(s) v(s) in every action, which is
    orthogonal to every direction that keeps π on the simplex."""
    M = MDP()
    π = M.policy()
    δ, v, q = M.δ_π(π), M.v_π(π), M.q_π(π)

    def L2(π_):
        return M.J(π_, δ) + (M.b + M.γ * δ @ M.P_π(π_) - δ * π_.sum(axis=1)) @ v

    g2 = fd_grad(L2, π)
    assert np.allclose(g2, δ[:, None] * (q - v[:, None]), atol=1e-8)
    g1 = M.grad_L(π, δ, v)[0]
    for _ in range(10):                                   # directions tangent to the simplex
        u = M.rng.normal(size=π.shape); u -= u.mean(axis=1, keepdims=True)
        assert np.isclose((g1 * u).sum(), (g2 * u).sum())


def test_derivative_wrt_initial_distribution():
    "Since b = (1-γ) p0, dJ_π/dp0(s) = (1-γ) v_π(s)."
    M = MDP()
    π = M.policy()
    def J(p0):
        M.p0 = p0
        return M.J(π)
    p0 = M.p0.copy()
    g = fd_grad(J, p0)
    M.p0 = p0
    assert np.allclose(g, (1 - M.γ) * M.v_π(π), atol=1e-8)


def test_value_is_marginal_value():
    "dJ_π/db = v_π: J_π as a function of the restart mass b."
    M = MDP()
    π = M.policy()
    assert np.allclose(fd_grad(lambda b: M.J(π, M.δ_π(π, b)), M.b), M.v_π(π), atol=1e-8)


def test_backprop_computes_value_function():
    """Backprop (PyTorch) through the post's program for J_π returns dJ_π/db = v_π and
    dJ_π/dπ(a|s) = δ_π(s) q_π(s,a)."""
    torch = pytest.importorskip("torch")
    M = MDP()
    t = lambda x: torch.tensor(x, dtype=torch.float64)
    r, p, γ, I = t(M.r), t(M.p), M.γ, t(M.I)
    π, b = t(M.policy()).requires_grad_(), t(M.b).requires_grad_()
    π_ = π.detach().numpy()
    v_π, δ_π, q_π = M.v_π(π_), M.δ_π(π_), M.q_π(π_)

    def J(π, b):                                   # the program for J, in torch
        r_π = torch.einsum('sa,sa->s', π, r)
        P_π = torch.einsum('sa,sat->st', π, p)
        δ = torch.linalg.solve(I - γ * P_π.T, b)
        return δ @ r_π

    J(π, b).backward()                             # backprop
    assert np.allclose(b.grad, v_π)                # the value function
    assert np.allclose(π.grad, δ_π[:, None] * q_π) # the policy gradient


def test_successor_representation():
    """M_π = (I - γ P_π)⁻¹ = Σ_t γᵗ P_πᵗ is the successor representation: M_π(s, s') is the
    expected discounted number of visits to s' starting from s.  δ_πᵀ = bᵀ M_π, v_π = M_π r_π,
    and M_π(s, s') = dδ_π(s')/db(s) = dv_π(s)/dr_π(s') = d²J_π/db(s)dr_π(s').  With r_π = Φ w, v_π = Ψ_π w, where
    Ψ_π = M_π Φ are the successor features."""
    M = MDP()
    π = M.policy()
    P, r, b, γ = M.P_π(π), M.r_π(π), M.b, M.γ
    M_π = np.linalg.inv(M.I - γ * P)
    series = sum(γ**t * np.linalg.matrix_power(P, t) for t in range(500))
    assert np.allclose(M_π, series)                        # expected discounted visits
    assert np.allclose(M_π, M.I + γ * P @ M_π)             # a Bellman equation for M_π
    assert np.allclose(b @ M_π, M.δ_π(π))                  # rows: occupancy measures
    assert np.allclose(M_π @ r, M.v_π(π))                  # v_π = M_π r_π
    v = lambda r_: np.linalg.solve(M.I - γ * P, r_)
    assert np.allclose(fd_grad(lambda b_: M.δ_π(π, b_), b), M_π.T, atol=1e-6)  # dδ_π(s')/db(s)
    assert np.allclose(fd_grad(v, r), M_π, atol=1e-6)      # dv_π(s)/dr_π(s')
    J = lambda b_, r_: M.δ_π(π, b_) @ r_                   # J_π as a function of b and r_π
    dJ_db = lambda r_: fd_grad(lambda b_: J(b_, r_), b, eps=1e-3)  # (J is bilinear, so central
    d2J = fd_grad(dJ_db, r, eps=1e-3)                      #  differences are exact)
    assert np.allclose(d2J, M_π, atol=1e-8)                # d²J_π/db(s)dr_π(s'), [s, s']
    Φ = M.rng.normal(size=(M.S, 3))
    w = M.rng.normal(size=3)
    Ψ = M_π @ Φ                                            # successor features
    assert np.allclose(v(Φ @ w), Ψ @ w)                    # v_π = Ψ_π w when r_π = Φ w


# ----------------------------------------------------------------------------
# The Optimal Value Function Is the Optimal Multiplier

def test_lp_multipliers_are_optimal_values():
    """The LP over μ = δ π has multipliers λ = v*, the multipliers on μ >= 0 are
    η* = v* - q* >= 0, complementary slackness holds, and there is no duality gap."""
    M = MDP()
    μ, λ, η = M.lp()
    v, q = M.v_star(), M.q_star()
    assert np.allclose(λ, v, atol=1e-8)
    assert np.allclose(η, v[:, None] - q, atol=1e-8)
    assert np.allclose(η, M.slack(v), atol=1e-8)
    assert np.all(η >= -1e-10)
    assert np.allclose(μ * η, 0, atol=1e-10)
    assert np.isclose((μ * M.r).sum(), M.b @ v)
    π = greedy(q)                                         # μ factors as δ_π* π*
    assert np.allclose(μ, M.δ_π(π)[:, None] * π, atol=1e-8)
    assert np.allclose(M.dual_lp(), v, atol=1e-8)


def test_lp_lagrangian_gives_the_dual():
    """For the LP's Lagrangian L(μ, λ, η) = Σ μ r + Σ_s' λ(s')(b(s') + γ Σ μ p - Σ_a μ(s',a)) + Σ η μ,
    ∂L/∂μ(s,a) = q_λ(s,a) - λ(s) + η(s,a) at every μ, λ, η.  L is linear in μ, so it is bounded
    in μ only where that coefficient is zero, i.e., η = λ - q_λ; there every μ term cancels and
    L = bᵀλ, the dual objective."""
    M = MDP()
    def L(μ, λ, η):
        return ((μ * M.r).sum() + λ @ (M.b + M.γ * np.einsum('sa,sat->t', μ, M.p) - μ.sum(1))
                + (η * μ).sum())
    μ, λ, η = M.rng.uniform(0, 1, (M.S, M.A)), M.rng.normal(size=M.S), M.rng.uniform(0, 1, (M.S, M.A))
    assert np.allclose(fd_grad(lambda x: L(x, λ, η), μ), M.q(λ) - λ[:, None] + η, atol=1e-8)
    η = M.slack(λ)                                          # η = λ - q_λ
    assert np.allclose(fd_grad(lambda x: L(x, λ, η), μ), 0, atol=1e-8)
    for _ in range(5):
        assert np.isclose(L(M.rng.uniform(0, 1, (M.S, M.A)), λ, η), M.b @ λ)


def test_lp_duality_proof():
    """The proof's steps.  v* is dual feasible; μ* = δ_π* π* is primal feasible with the same
    objective, so both are optimal (weak duality); and since δ_π* >= b > 0, complementary
    slackness makes any dual optimum solve the backward pass for π*, so it equals v*."""
    M = MDP()
    v, q = M.v_star(), M.q_star()
    π = greedy(q)
    assert np.allclose(M.v_π(π), v)                       # a greedy policy attains v*
    assert np.all(M.slack(v) >= -1e-12)                   # dual feasible
    δ = M.δ_π(π)
    μ = δ[:, None] * π
    assert np.all(μ >= 0)                                 # primal feasible:
    assert np.allclose(μ.sum(1), M.b + M.γ * np.einsum('sa,sat->t', μ, M.p))
    assert np.isclose((μ * M.r).sum(), M.b @ v)           # equal objectives
    assert np.all(δ >= M.b - 1e-15) and np.all(M.b > 0)   # δ_π* >= b > 0
    # Weak duality: every primal-feasible value is below every dual-feasible value.
    for _ in range(20):
        π_ = M.policy()
        λ = v + M.rng.uniform(0, 1) * np.ones(M.S)        # feasible: slack grows by (1-γ)c
        assert M.J(π_) <= M.b @ λ + 1e-12
    # Tight wherever μ* > 0: any such λ solves λ = r_π* + γ P_π* λ, whose only solution is v*.
    assert np.allclose(np.linalg.solve(M.I - M.γ * M.P_π(π), M.r_π(π)), v)


def test_kkt_at_optimum():
    """The LP's Lagrangian  L(μ, λ, η) = Σ μ r + λ·(b + γ Σ μ p - Σ_a μ) + Σ η μ  is stationary at
    μ* = δ_π* π*, λ = v*, η = v* - q*, and every other KKT condition holds."""
    M = MDP()
    v, q = M.v_star(), M.q_star()
    π = greedy(q)
    μ, η = M.δ_π(π)[:, None] * π, M.slack(v)

    def L(μ_, λ, η_):
        c = M.b + M.γ * np.einsum('sa,sat->t', μ_, M.p) - μ_.sum(axis=1)
        return (μ_ * M.r).sum() + λ @ c + (η_ * μ_).sum()

    assert np.allclose(fd_grad(lambda x: L(x, v, η), μ), 0, atol=1e-8)    # stationarity
    assert np.allclose(fd_grad(lambda x: L(μ, x, η), v), 0, atol=1e-8)    # primal feasibility
    assert np.all(μ >= 0) and np.all(η >= -1e-12)                         # μ >= 0, η >= 0
    assert np.allclose(μ * η, 0)                                          # complementary slackness


def test_dual_lp_without_full_support():
    """If p0(s) = 0 for some s, v* still solves the dual LP, but other solutions can differ from
    v* off the states that p0 reaches by optimal actions.  On those states every dual optimum
    equals v*.  Here state 0 is never reached, so raising λ(0) changes neither feasibility nor
    the objective."""
    M = MDP()
    M.p[:, :, 0] = 0; M.p /= M.p.sum(axis=2, keepdims=True)
    M.p0[0] = 0; M.p0 /= M.p0.sum()
    v, q = M.v_star(), M.q_star()
    assert np.isclose(M.b @ M.dual_lp(), M.b @ v)          # v* attains the optimum
    assert np.all(M.slack(v) >= -1e-12)
    other = v + np.eye(M.S)[0]
    assert np.all(M.slack(other) >= -1e-12) and np.isclose(M.b @ other, M.b @ v)
    # States reached from p0's support by optimal actions; maximize λ(s) over the dual optima.
    opt = q >= v[:, None] - 1e-9
    R = M.p0 > 0
    while True:
        R2 = R | np.einsum('sa,sat->t', R[:, None] & opt, M.p > 0).astype(bool)
        if (R2 == R).all(): break
        R = R2
    S, A = M.S, M.A
    A_ub = (M.γ * M.p - M.I[:, None, :]).reshape(S * A, S)
    for s in np.flatnonzero(R):
        res = linprog(-M.I[s], A_ub=A_ub, b_ub=-M.r.ravel(), A_eq=M.b[None], b_eq=[M.b @ v],
                      bounds=(None, None), method='highs')
        assert res.status == 0 and np.isclose(res.x[s], v[s], atol=1e-6)


def figure_mdp():
    "The two-state, two-action MDP in the figure (example (d) of Dadashi et al., 2019)."
    M = MDP(S=2, A=2)
    M.p = np.array([[0.7, 0.3], [0.99, 0.01], [0.2, 0.8], [0.99, 0.01]]).reshape(2, 2, 2)
    M.r = np.array([-0.45, -0.1, 0.5, 0.5]).reshape(2, 2)
    M.p0 = np.ones(2) / 2
    return M


def test_value_polytope_and_dual_region():
    """The two-state MDP in the figure (example (d) of Dadashi et al., 2019).  Every v_π lies
    below v*, every feasible λ lies above it, and they meet only at v*.  A policy that always
    plays a in s has v_π on the line where constraint (s, a) holds with equality."""
    M = figure_mdp()
    v_star, b = M.v_star(), M.b
    rng = np.random.default_rng(0)
    for _ in range(500):
        x = rng.uniform(size=2)
        π = np.stack([x, 1 - x], axis=1)
        v = M.v_π(π)
        assert np.all(v <= v_star + 1e-12)                 # the polytope is below v*
        assert b @ v <= b @ v_star + 1e-12                 # J_π <= J*
        for s in range(2):                                 # the line theorem
            for a in range(2):
                π_sa = π.copy(); π_sa[s] = np.eye(2)[a]
                assert np.isclose(M.slack(M.v_π(π_sa))[s, a], 0)
        λ = v_star + rng.uniform(-1, 1, size=2)
        if np.all(M.slack(λ) >= 0):                        # dual feasible
            assert np.all(λ >= v_star - 1e-12) and b @ λ >= b @ v_star - 1e-12
    assert np.all(M.slack(v_star) >= -1e-12)
    assert np.all(np.isclose(M.slack(v_star), 0, atol=1e-10).sum(axis=1) == 1)  # one tight line per state
    assert np.allclose(M.dual_lp(), v_star, atol=1e-8)


def test_value_polytope_is_not_convex():
    """v is some v_π iff  min_a q_v(s,a) <= v(s) <= max_a q_v(s,a)  for every s.  The upper
    bound asks for *some* action, a union of half-spaces, so the value polytope need not be
    convex; the dual constraints ask it of *every* action, an intersection.  Occupancy measures
    for one b are convex all the same, and so is the set of returns J_π = bᵀv_π."""
    M = figure_mdp()
    rng = np.random.default_rng(0)

    def in_bracket(v):
        q = M.q(v)
        return np.all(q.min(axis=1) <= v + 1e-10) and np.all(v <= q.max(axis=1) + 1e-10)

    def policy_for(v):
        "Mix the worst and best actions under q_v so that Σ_a π(a|s) q_v(s,a) = v(s)."
        q, π = M.q(v), np.zeros((M.S, M.A))
        for s in range(M.S):
            lo, hi = q[s].argmin(), q[s].argmax()
            w = 1.0 if q[s, hi] == q[s, lo] else (v[s] - q[s, lo]) / (q[s, hi] - q[s, lo])
            π[s, hi] += w; π[s, lo] += 1 - w
        return π

    def random_policy():
        x = rng.uniform(size=2)
        return np.stack([x, 1 - x], axis=1)

    # Every value function is in the bracket ...
    for _ in range(2000):
        assert in_bracket(M.v_π(random_policy()))
    # ... and every point in the bracket is a value function.
    hits = 0
    for _ in range(20000):
        v = rng.uniform([-2.6, -1.9], [0.2, 1.9])
        if in_bracket(v):
            hits += 1
            assert np.allclose(M.v_π(policy_for(v)), v)
    assert hits > 100

    # Not convex: the midpoint of two value functions can leave the bracket, so no policy has it.
    corners = [M.v_π(np.eye(2)[[a0, a1]]) for a0 in range(2) for a1 in range(2)]
    mids = [(u + w) / 2 for u in corners for w in corners]
    assert any(not in_bracket(m) for m in mids)

    # For one b, occupancy measures are convex: the midpoint μ of two occupancy measures is
    # the occupancy measure of π(a|s) = μ(s,a)/δ(s), and its return is the midpoint of theirs.
    for _ in range(100):
        π1, π2 = random_policy(), random_policy()
        μ1, μ2 = M.δ_π(π1)[:, None] * π1, M.δ_π(π2)[:, None] * π2
        μ = (μ1 + μ2) / 2
        δ = μ.sum(axis=1)
        π = μ / δ[:, None]
        assert np.allclose(M.δ_π(π)[:, None] * π, μ)
        assert np.isclose(M.J(π), (M.J(π1) + M.J(π2)) / 2)


def test_optimal_value_is_marginal_value():
    """v* is the marginal value of probability: the derivative of the optimal return
    J* = max_μ Σ μ r, as a function of the restart mass b, is v* (the envelope theorem:
    dJ*/db is the partial derivative of the Lagrangian, which is the multiplier λ = v*)."""
    M = MDP()
    J_star = lambda b: (M.lp(b=b)[0] * M.r).sum()
    # The optimal policy does not depend on b > 0, so J* = bᵀv* is linear near b and
    # central differences are exact up to the LP's tolerance.
    assert np.allclose(fd_grad(J_star, M.b, eps=1e-4), M.v_star(), atol=1e-6)


def test_least_element():
    """The dual feasible set is closed under elementwise min and has least element v*:
    every feasible λ satisfies λ >= v*, so every b > 0 picks out the same minimizer and the same
    optimal policy is optimal from every start distribution."""
    M = MDP()
    v = M.v_star()
    def feasible_above():                                 # v* + u with u >= γ p u for every a
        u = M.rng.uniform(0, 2, M.S)
        for _ in range(2000): u = np.maximum(u, M.γ * (M.p @ u).max(axis=1))
        return v + u
    for _ in range(50):
        λ1, λ2 = feasible_above(), feasible_above()
        assert np.all(M.slack(np.minimum(λ1, λ2)) >= -1e-10)
    for _ in range(50):                                   # feasible points not built above v*:
        λ = v + M.rng.normal(scale=5, size=M.S)          # start partly below v* and raise
        assert np.any(λ < v)                              # λ <- max(λ, Tλ) until λ >= Tλ
        for _ in range(5000):
            new = np.maximum(λ, M.q(λ).max(axis=1))
            if np.allclose(new, λ, atol=0, rtol=0): break
            λ = new
        assert np.all(M.slack(λ) >= -1e-10)                # feasible
        assert np.all(λ >= v - 1e-9)                       # and above v*
    policies = set()
    for _ in range(10):
        M.p0 = M.rng.dirichlet(np.full(M.S, 0.3)) + 1e-6; M.p0 /= M.p0.sum()
        μ, λ, _ = M.lp()
        assert np.allclose(λ, v, atol=1e-7)
        policies.add(tuple(μ.argmax(axis=1)))
    assert len(policies) == 1


# ----------------------------------------------------------------------------
# Algorithms Are Strategies for the Lagrangian

def test_policy_iteration_skips_the_occupancy():
    """Scaling by δ(s) >= 0 doesn't change step 3: greedy in q_π gives the same iterates as greedy
    in δ_π q_π.  Where δ_π(s) = 0 (no transition enters state 0 and p0(0) = 0), the two can
    choose different actions there, but the returns are the same at every iteration."""
    for unvisited in (False, True):
        M = MDP()
        if unvisited:
            M.p[:, :, 0] = 0; M.p /= M.p.sum(axis=2, keepdims=True)
            M.p0[0] = 0; M.p0 /= M.p0.sum()
        π1 = π2 = M.policy()
        for _ in range(30):
            π1 = greedy(M.q_π(π1))                                    # usual policy iteration
            π2 = greedy(M.δ_π(π2)[:, None] * M.q_π(π2))               # step 3 with δ
            assert np.isclose(M.J(π1), M.J(π2))
            if not unvisited:
                assert np.allclose(π1, π2)
        assert np.isclose(M.J(π1), (M.lp()[0] * M.r).sum())


def test_policy_iteration_is_block_coordinate():
    """Solve for δ, solve for λ, then maximize L over π in the simplex: policy iteration.  It
    reaches the LP's optimum, and J_π never decreases."""
    M = MDP()
    π, Js = M.policy(), []
    for _ in range(100):
        δ, λ = M.δ_π(π), M.v_π(π)                          # ∂_λ L = 0, ∂_δ L = 0
        Js.append(M.L(π, δ, λ))                            # = J_π
        new = greedy(M.grad_L(π, δ, λ)[0])                 # L is linear in π(.|s): greedy in δ q
        if np.allclose(new, π): break
        π = new
    μ = M.lp()[0]
    assert np.all(np.diff(Js) >= -1e-12)
    assert np.isclose(Js[-1], (μ * M.r).sum())
    assert len(Js) < 20


def test_occupancy_derivative():
    """dδ_π(s'')/dπ(a|s) = γ δ_π(s) Σ_s' p(s'|s,a) M_π(s', s''): extra probability on a in s sends
    mass γ δ_π(s) p(s'|s,a) to each s', and M_π carries it on.  So the indirect effect,
    Σ_s'' e(s'') dδ_π(s'')/dπ(a|s), is γ δ_π(s) Σ_s' p(s'|s,a) (M_π e)(s')."""
    M = MDP()
    π = M.policy()
    δ, γ = M.δ_π(π), M.γ
    M_π = np.linalg.inv(M.I - γ * M.P_π(π))
    dδ = fd_grad(M.δ_π, π)                                 # [s'', s, a]
    assert np.allclose(dδ, np.einsum('s,sat,tu->usa', γ * δ, M.p, M_π), atol=1e-8)
    λ = M.v_π(π) + M.rng.normal(size=M.S)
    e = M.grad_L(π, δ, λ)[1]
    assert np.allclose(np.einsum('u,usa->sa', e, dδ), γ * δ[:, None] * (M.p @ (M_π @ e)), atol=1e-8)


def test_actor_critic_bias():
    """With critic multipliers λ, the actor steps along ∂L/∂π(a|s) = δ_π(s) q_λ(s,a).  Its error is
    the indirect effect: dJ_π/dπ(a|s) - δ_π(s) q_λ(s,a) = γ δ_π(s) Σ_s' p(s'|s,a) (M_π e)(s'),
    where e = r_π + γ P_π λ - λ = ∂_δ L is the critic's expected TD error, and M_π e = v_π - λ."""
    M = MDP()
    π = M.policy()
    δ, v, γ = M.δ_π(π), M.v_π(π), M.γ
    M_π = np.linalg.inv(M.I - γ * M.P_π(π))
    λ = v + M.rng.normal(size=M.S)                         # an imperfect critic
    e = M.r_π(π) + γ * M.P_π(π) @ λ - λ                    # expected TD error
    assert np.allclose(e, M.grad_L(π, δ, λ)[1])            # = ∂_δ L
    assert np.allclose(M_π @ e, v - λ)
    actor = M.grad_L(π, δ, λ)[0]                           # δ_π(s) q_λ(s,a)
    bias = γ * δ[:, None] * (M.p @ (M_π @ e))
    assert np.allclose(fd_grad(M.J, π) - actor, bias, atol=1e-8)


def test_bias_can_vanish_with_td_errors():
    """The bias vanishes when e = 0, but not only then: it is γ δ_π(s) Σ_s' p(s'|s,a)(v_π - λ)(s'),
    so a critic error in a state that no transition enters (state 0 here) is invisible to the actor."""
    M = MDP()
    M.p[:, :, 0] = 0; M.p /= M.p.sum(axis=2, keepdims=True)
    π = M.policy()
    δ, v = M.δ_π(π), M.v_π(π)
    λ = v + M.I[0]                                         # wrong only in state 0
    e = M.r_π(π) + M.γ * M.P_π(π) @ λ - λ
    assert not np.allclose(e, 0)
    assert np.allclose(fd_grad(M.J, π), M.grad_L(π, δ, λ)[0], atol=1e-8)   # no bias


def test_critic_sweeps():
    """K sweeps of the backward pass, λ <- r_π + γ P_π λ, shrink v_π - λ by γ per sweep in the max
    norm, so the actor's bias is at most γ^(K+1) δ_π(s) ‖v_π - λ_0‖∞.  K = ∞ is exact."""
    M = MDP()
    π = M.policy()
    δ, v, γ = M.δ_π(π), M.v_π(π), M.γ
    λ = λ0 = np.zeros(M.S)
    for K in range(1, 60):
        prev = np.abs(v - λ).max()
        λ = M.r_π(π) + γ * M.P_π(π) @ λ
        assert np.abs(v - λ).max() <= γ * prev + 1e-12      # each sweep shrinks the error by γ
        bias = δ[:, None] * (M.q_π(π) - M.q(λ))
        assert np.all(np.abs(bias) <= γ**(K + 1) * δ[:, None] * np.abs(v - λ0).max() + 1e-12)


def test_compatible_critic():
    """For π_θ, the actor uses the critic only through Σ_{s,a} μ(s,a) q̂(s,a) d log π_θ(a|s)/dθ,
    with μ = δ_π π.  Critic errors orthogonal to the scores under μ are invisible, and the critic
    q̂ = wᵀ d log π_θ/dθ, fit to q_π by least squares weighted by μ, gives the exact gradient
    though q̂ ≠ q_π."""
    M = MDP()
    F = M.rng.normal(size=(M.S, M.A, 3))                   # log-linear policy, 3 parameters
    def policy(θ):
        z = F @ θ
        return softmax(z, axis=1)
    θ = M.rng.normal(size=3)
    π = policy(θ)
    μ = M.δ_π(π)[:, None] * π
    ψ = F - np.einsum('sa,sak->sk', π, F)[:, None, :]      # scores d log π_θ(a|s)/dθ
    actor = lambda q_hat: np.einsum('sa,sak,sa->k', μ, ψ, q_hat)
    exact = fd_grad(lambda θ_: M.J(policy(θ_)), θ)
    q = M.q_π(π)
    assert np.allclose(actor(q), exact, atol=1e-7)
    w = np.linalg.solve(np.einsum('sa,sak,saj->kj', μ, ψ, ψ), actor(q))
    q_hat = ψ @ w                                          # the compatible critic
    assert not np.allclose(q_hat, q)
    assert np.allclose(actor(q_hat), exact, atol=1e-7)
    err = M.rng.normal(size=q.shape)                       # an error orthogonal to the scores
    c = np.linalg.solve(np.einsum('sa,sak,saj->kj', μ, ψ, ψ), actor(err))
    err -= ψ @ c
    assert np.allclose(actor(q + err), exact, atol=1e-7)


def test_compatible_critic_weights_are_natural_gradient():
    """Kakade (2002), Theorem 1: the compatible critic's least-squares weights are the natural
    gradient, w = F⁻¹ dJ/dθ, where F = Σ_{s,a} μ(s,a) ψ ψᵀ (ψ = d log π_θ(a|s)/dθ) is the Fisher
    information of the policy under δ_π.  Here F is computed independently, as the Hessian of the
    δ_π-weighted KL divergence between π_θ and π_θ'."""
    M = MDP()
    feats = M.rng.normal(size=(M.S, M.A, 3))
    policy = lambda θ: softmax(feats @ θ, axis=1)
    θ = M.rng.normal(size=3)
    π = policy(θ)
    δ = M.δ_π(π)
    μ = δ[:, None] * π
    ψ = fd_grad(lambda t: np.log(policy(t)), θ)            # scores, by finite differences
    w = np.linalg.lstsq(np.sqrt(μ).reshape(-1, 1) * ψ.reshape(-1, 3),
                        (np.sqrt(μ) * M.q_π(π)).ravel(), rcond=None)[0]   # μ-weighted fit to q_π
    kl = lambda t: δ @ (π * (np.log(π) - np.log(policy(t)))).sum(axis=1)
    fisher = fd_grad(lambda t: fd_grad(kl, t, eps=1e-4), θ, eps=1e-4)     # Hessian of the KL at θ
    dJ = fd_grad(lambda t: M.J(policy(t)), θ)
    assert np.allclose(w, np.linalg.solve(fisher, dJ), rtol=1e-4, atol=1e-6)


def test_restarted_pdhg():
    """Saddle-point methods on the LP, max over μ >= 0 and min over λ of
    L(μ, λ) = Σ μ r + λᵀ(b - K μ), where (K μ)(s') = Σ_a μ(s',a) - γ Σ_{s,a} p(s'|s,a) μ(s,a).
    On a 50-state MDP, extragradient with a guessed step size makes no progress in 40,000
    matrix-vector products; PDHG with a step size tied to ‖K‖, restarts from the running
    average, and primal weight ω = 1/(1-γ) reaches ‖λ - v*‖∞ < 1e-8 in about 5,000.  Value
    iteration needs about 200.  The primal weight balances the scales: Σ μ* = 1, while v* has
    entries of size up to ‖r‖/(1-γ).  (saddle_lp.py, in this folder, has the full comparison.)"""
    M = MDP(S=50, A=5)
    S, A, γ, r, b = M.S, M.A, M.γ, M.r.ravel(), M.b
    K = np.repeat(M.I, A, axis=1) - γ * M.p.reshape(S * A, S).T      # μ flattened to [s*A + a]
    v_star = M.v_star()
    kkt = lambda μ, λ: np.sqrt(np.sum((K @ μ - b)**2) + np.sum(np.maximum(0, r - K.T @ λ)**2)
                               + (r @ μ - b @ λ)**2)
    def products(step, cost, budget):
        μ, λ = np.zeros(S * A), np.zeros(S)
        for t in range(1, budget // cost + 1):
            μ, λ = step(μ, λ)
            if np.abs(λ - v_star).max() < 1e-8: return t * cost
    def extragradient(μ, λ, α=0.1):
        μh, λh = np.maximum(μ + α * (r - K.T @ λ), 0), λ - α * (b - K @ μ)
        return np.maximum(μ + α * (r - K.T @ λh), 0), λ - α * (b - K @ μh)
    assert products(extragradient, 4, 40000) is None
    μ, λ = np.zeros(S * A), np.zeros(S)
    for _ in range(40000 // 4): μ, λ = extragradient(μ, λ)
    assert np.abs(λ - v_star).max() > 0.75 * np.abs(v_star).max()   # hardly closer than λ = 0
    α, ω = 0.9 / np.linalg.norm(K, 2), 1 / (1 - γ)
    st = dict(n=0, sum_μ=0, sum_λ=0, e0=kkt(np.zeros(S * A), np.zeros(S)))
    def restarted_pdhg(μ, λ):
        μ_new = np.maximum(μ + α / ω * (r - K.T @ λ), 0)
        λ = λ - α * ω * (b - K @ (2 * μ_new - μ)); μ = μ_new
        st['n'] += 1; st['sum_μ'] = st['sum_μ'] + μ; st['sum_λ'] = st['sum_λ'] + λ
        if st['n'] % 64 == 0:
            avg = (st['sum_μ'] / st['n'], st['sum_λ'] / st['n'])
            e, μ_r, λ_r = min([(kkt(*avg), *avg), (kkt(μ, λ), μ, λ)], key=lambda c: c[0])
            if e <= 0.2 * st['e0']: μ, λ = μ_r, λ_r; st.update(n=0, sum_μ=0, sum_λ=0, e0=e)
        return μ, λ
    n = products(restarted_pdhg, 2, 40000)
    assert n is not None and 4500 < n < 5500                        # about 5,000
    λ, t = np.zeros(S), 0
    while np.abs(λ - v_star).max() >= 1e-8: λ, t = M.q(λ).max(axis=1), t + 1   # value iteration
    assert 180 < t < 210                                            # about 200
    π_star = greedy(M.q(v_star))                    # why ω = 1/(1-γ): the scales of μ* and v*
    assert np.isclose((M.δ_π(π_star)[:, None] * π_star).sum(), 1)      # Σ μ* = 1
    assert np.abs(v_star).max() <= np.abs(M.r).max() / (1 - γ)          # |v*| <= ‖r‖/(1-γ)


# ----------------------------------------------------------------------------
# Generalizations

def test_average_reward_multiplier_is_gain():
    """Average reward (unichain): drop γ and b, and add Σ μ = 1.  Its multiplier is the optimal gain g*, and
    the balance multipliers h* satisfy  g* + h*(s) = max_a r(s,a) + Σ_s' p(s'|s,a) h*(s')."""
    M = MDP()                     # dense random p makes every policy ergodic
    μ, y, _ = M.lp(average=True)
    h, g = y[:M.S], y[M.S]
    assert np.isclose(g, (μ * M.r).sum())
    assert np.allclose(g + h, (M.r + M.p @ h).max(axis=1), atol=1e-8)
    h = h + 1                     # unique only up to an added constant
    assert np.allclose(g + h, (M.r + M.p @ h).max(axis=1), atol=1e-8)


def test_entropy_term_is_concave():
    """-τ Σ μ(s,a) log π(a|s), with π = μ/Σ_a μ, is concave in μ (it is a sum of perspectives of
    the entropy).  Check midpoint concavity at random pairs."""
    M = MDP()
    τ = 0.3
    H = lambda μ: -τ * (μ * np.log(μ / μ.sum(axis=1, keepdims=True))).sum()
    for _ in range(200):
        μ1, μ2 = M.rng.uniform(0, 1, (2, M.S, M.A)) ** 3 + 1e-9
        assert H((μ1 + μ2) / 2) >= (H(μ1) + H(μ2)) / 2 - 1e-12


def test_entropy_regularized():
    """With τ times the occupancy-weighted entropy of π added to the objective, the Lagrangian
    conditions give τ log π(a|s) = q(s,a) - λ(s) and λ(s) = τ log Σ_a exp(q(s,a)/τ)."""
    M = MDP()
    τ = 0.3
    λ = np.zeros(M.S)
    for _ in range(2000):                                  # soft value iteration
        λ = τ * logsumexp(M.q(λ) / τ, axis=1)
    π = np.exp((M.q(λ) - λ[:, None]) / τ)
    assert np.allclose(π.sum(axis=1), 1)

    def L(μ, λ_):
        m = μ.sum(axis=1)
        c = M.b + M.γ * np.einsum('sa,sat->t', μ, M.p) - m
        return (μ * M.r).sum() - τ * (μ * np.log(μ / m[:, None])).sum() + λ_ @ c

    μ = M.δ_π(π)[:, None] * π
    # (small step: the entropy term curves sharply where μ is small)
    assert np.allclose(fd_grad(lambda x: L(x, λ), μ, eps=1e-8), 0, atol=1e-6)   # ∂_μ L = 0
    assert np.allclose(fd_grad(lambda x: L(μ, x), λ), 0, atol=1e-8)             # ∂_λ L = 0

    J_τ = lambda π_: M.δ_π(π_) @ (π_ * (M.r - τ * np.log(π_))).sum(axis=1)
    assert np.isclose(J_τ(π), M.b @ λ)
    for _ in range(20):
        assert J_τ(M.policy()) <= J_τ(π) + 1e-12


def constrained_lp(M, c, C, b=None):
    """max_μ Σ μ r  s.t. the balance equations, Σ μ c <= C, μ >= 0, solved by the dual simplex
    method, which returns a vertex.  Returns μ, the balance multipliers λ, and the budget's ν >= 0."""
    S, A = M.S, M.A
    b = M.b if b is None else b
    A_eq = (M.I[:, :, None] - M.γ * M.p.transpose(2, 0, 1)).reshape(S, S * A)
    res = linprog(-M.r.ravel(), A_ub=c.reshape(1, -1), b_ub=[C], A_eq=A_eq, b_eq=b,
                  bounds=(0, None), method='highs-ds')
    assert res.success, res.message
    return res.x.reshape(S, A), -res.eqlin.marginals, -res.ineqlin.marginals[0]


def cmdp(S=12, A=4):
    "An MDP with a cost c(s,a) and a budget C halfway between the least cost and the cost of π*."
    M = MDP(S, A)
    c = np.random.default_rng(1).uniform(0, 1, size=(M.S, M.A))
    least = linprog(c.ravel(), A_eq=(M.I[:, :, None] - M.γ * M.p.transpose(2, 0, 1)).reshape(M.S, -1),
                    b_eq=M.b, bounds=(0, None), method='highs').fun
    π_star = greedy(M.q_star())
    C = (least + (M.δ_π(π_star)[:, None] * π_star * c).sum()) / 2
    return M, c, C


def test_constrained_mdp_multipliers():
    """A constrained MDP adds Σ μ c <= C with a multiplier ν >= 0.  At the optimum, λ* = v* for the
    reward r - ν* c, ν* = dJ*/dC, and the budget binds (complementary slackness, ν* > 0)."""
    M, c, C = cmdp()
    μ, λ, ν = constrained_lp(M, c, C)
    assert ν > 1e-3 and np.isclose((μ * c).sum(), C)          # the budget binds
    Mν = MDP(); Mν.r = M.r - ν * c                             # same p, p0, γ (same seed)
    assert np.allclose(λ, Mν.v_star(), atol=1e-8)              # λ* = v* of r - ν* c
    J_star = lambda C_: (constrained_lp(M, c, C_)[0] * M.r).sum()
    ε = 1e-6
    assert np.isclose((J_star(C + ε) - J_star(C - ε)) / (2 * ε), ν, rtol=1e-5)   # ν* = dJ*/dC
    assert np.isclose((μ * M.r).sum(), M.b @ λ + ν * C)        # no duality gap


def test_constrained_policy_gradient():
    """For fixed ν, the gradient of the Lagrangian J^r_π - ν J^c_π is δ_π(s) (q^r_π - ν q^c_π)(s,a):
    one backward pass per output."""
    M, c, C = cmdp()
    Mc = MDP(); Mc.r = c
    π, ν = M.policy(), 0.7
    f = lambda π_: M.J(π_) - ν * Mc.J(π_)
    assert np.allclose(fd_grad(f, π), M.δ_π(π)[:, None] * (M.q_π(π) - ν * Mc.q_π(π)), atol=1e-8)


def test_gradient_td_auxiliary_is_dual_variable():
    """Gradient TD (Liu et al., 2015).  With features Φ and on-policy weights D = diag(δ_π), let
    A = ΦᵀD(I - γP_π)Φ, b = ΦᵀD r_π, C = ΦᵀDΦ.  The saddle function L(θ, y) = (b - Aθ)ᵀy - ½ yᵀCy
    has max_y L = ½ MSPBE(θ) = ½ ‖b - Aθ‖²_{C⁻¹}, attained at y*(θ) = C⁻¹(b - Aθ), and GTD2's
    expected updates, θ += α Aᵀy and y += α (b - Aθ - Cy), are gradient descent in θ and ascent
    in y on L.  So GTD2's auxiliary weight vector y is the dual variable, and the iteration
    reaches the saddle point: the TD fixed point θ = A⁻¹b, with y = 0."""
    M = MDP()
    π = M.policy()
    Φ = M.rng.normal(size=(M.S, 3))
    D = np.diag(M.δ_π(π))
    A = Φ.T @ D @ (np.eye(M.S) - M.γ * M.P_π(π)) @ Φ
    b, C = Φ.T @ D @ M.r_π(π), Φ.T @ D @ Φ
    L = lambda θ, y: (b - A @ θ) @ y - y @ C @ y / 2
    mspbe = lambda θ: (b - A @ θ) @ np.linalg.solve(C, b - A @ θ)

    θ = M.rng.normal(size=3)
    y_star = np.linalg.solve(C, b - A @ θ)
    assert np.allclose(fd_grad(lambda y: L(θ, y), y_star), 0, atol=1e-8)        # y* maximizes L
    assert np.isclose(L(θ, y_star), mspbe(θ) / 2)
    y = M.rng.normal(size=3)
    assert np.allclose(fd_grad(lambda t: L(t, y), θ), -A.T @ y, atol=1e-8)       # GTD2's θ step
    assert np.allclose(fd_grad(lambda u: L(θ, u), y), b - A @ θ - C @ y, atol=1e-8)  # its y step

    α = 0.5 / np.linalg.norm(np.block([[np.zeros((3, 3)), A.T], [-A, -C]]), 2)
    for _ in range(200_000):
        θ, y = θ + α * A.T @ y, y + α * (b - A @ θ - C @ y)
    assert np.allclose(θ, np.linalg.solve(A, b), atol=1e-6) and np.allclose(y, 0, atol=1e-6)


def test_learned_adjoints_bias_the_gradient():
    """The critic-bias Proposition for any program: synthetic gradients.  Program: h1 = tanh(W1 x),
    h2 = tanh(W2 h1), J = w·h2, with Lagrangian L = w·h2 + λ1·(tanh(W1 x) - h1) + λ2·(tanh(W2 h1) - h2).
    J = L for any multipliers, so dJ/dW1 = ∂L/∂W1 + (∂L/∂h1)(dh1/dW1).  With exact λ2 = w and a
    learned λ1, the gradient error is the second term: the residual of the backward-pass equation
    for h1 times dh1/dW1, i.e., (λ1_true - λ1) ⊙ (1 - h1²) xᵀ."""
    rng = np.random.default_rng(0)
    x, W1, W2, w = rng.normal(size=3), rng.normal(size=(4, 3)), rng.normal(size=(5, 4)), rng.normal(size=5)
    J = lambda W1_: w @ np.tanh(W2 @ np.tanh(W1_ @ x))
    h1 = np.tanh(W1 @ x); h2 = np.tanh(W2 @ h1)
    L = lambda h1_, λ1, λ2: w @ h2 + λ1 @ (np.tanh(W1 @ x) - h1_) + λ2 @ (np.tanh(W2 @ h1_) - h2)
    λ2 = w                                                   # exact adjoint of h2
    λ1_true = W2.T @ ((1 - h2**2) * λ2)                      # exact adjoint of h1 (backprop)
    λ1 = λ1_true + rng.normal(size=4)                        # a learned (synthetic) adjoint
    used = np.outer(λ1 * (1 - h1**2), x)                     # ∂L/∂W1 with the learned adjoint
    residual = fd_grad(lambda h: L(h, λ1, λ2), h1)           # ∂L/∂h1, the backward-pass residual
    assert np.allclose(residual, λ1_true - λ1, atol=1e-8)
    dh1 = np.einsum('i,j,ik->ijk', 1 - h1**2, x, np.eye(4))  # dh1[k]/dW1[i,j]
    bias = np.einsum('k,ijk->ij', residual, dh1)
    assert np.allclose(fd_grad(J, W1) - used, bias, atol=1e-8)
    assert np.allclose(bias, np.outer((λ1_true - λ1) * (1 - h1**2), x), atol=1e-8)


if __name__ == '__main__':
    import inspect
    tests = [f for _, f in sorted(globals().items(), key=lambda kv: inspect.getsourcelines(kv[1])[1]
                                  if inspect.isfunction(kv[1]) else 0)
             if inspect.isfunction(f) and f.__name__.startswith('test_')]
    for f in tests:
        try:
            f()
            print(f'✓ {f.__name__}')
        except pytest.skip.Exception as e:
            print(f'- {f.__name__} (skipped: {e})')
    print(f'{len(tests)} checks run')
