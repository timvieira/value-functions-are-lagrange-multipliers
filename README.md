# Value Functions Are Lagrange Multipliers

The article *Value Functions Are Not Just Expected Returns*
([read it here](https://timvieira.github.io/value-functions-are-lagrange-multipliers/))
and the code that checks every claim in it.

The value function of a Markov decision process is usually defined as an expected
return. The article derives it instead as the Lagrange multiplier on the
flow-balance constraints of the state-visitation distribution, and follows that
view through the policy gradient theorem, the linear-programming formulation,
policy iteration, actor–critic methods and saddle-point solvers.

## Checking it yourself

Every ✓ in the article links to a test. To run them all:

```
pip install numpy scipy pytest torch   # torch is needed for one test only
make test                              # or: python -m pytest -v
```

| File | Contents |
|---|---|
| `test_value_functions.py` | The `MDP` class and one test per claim in the article |
| `test_article.py` | Checks that the code quoted in the article matches the source |
| `saddle_lp.py` | Saddle-point solvers for the LP (extragradient, PDHG, restarts) and their comparison: `make compare` |
| `content/` | The article's source, built with the [blog](https://github.com/timvieira/blog)'s `blog` tool |

## Building the article

`make dev` builds, watches and serves it; `make deploy` runs the tests, builds into
`docs/` and pushes. GitHub Pages serves `docs/`.
