# value-functions-are-lagrange-multipliers

A satellite article of the blog (`timvieira/blog`): the post is
`content/value-functions-are-not-just-expected-returns.md`, built by the blog's shared
`blog` tool (`blog.py`) into `docs/`, which GitHub Pages serves. The blog has a stub post
for it with `external_url:` pointing here.

## Rules

- **`make deploy` publishes the live article.** Only deploy when asked.
- **Keep `status: draft` and the draft banner** until timv says to publish.
- **Every claim gets a test.** A ✓ pill (`<a class="verified" href="test_value_functions.py#name">`)
  links each claim to its test; the build embeds the test's source in a popover. Run
  `make test` after changing code or claims, and rebuild (`blog build`) after changing the post.
- **Math changes wait for timv's yes** to the exact equations.
- **Inline citations are hyperlinks** (DOI, arXiv page, or an author's copy), verified before
  they are added. Never cite a paper whose claim has not been checked.
- **Links to code in prose** use full GitHub URLs
  (`https://github.com/timvieira/value-functions-are-lagrange-multipliers/blob/main/<file>`);
  pills use paths relative to the repo.

## Notation (the code and the article use the same names)

- **Math is written through concept macros**, defined in the post's `<macros>` block: each
  names what a symbol means, not how it looks. The plain name is an entry and a `b` prefix is
  the vector: `\val_\pol(s)` and `\bval_\pol` (v), `\occ`/`\bocc` (δ), `\mult`/`\bmult` (λ),
  `\rew`/`\brew` (r), `\trans` (p), `\Trans`/`\bTrans` (P), `\restart`/`\brestart` (b),
  `\init`/`\binit` (p₀), `\qval` (q), `\ret` (J), `\sr`/`\bsr` (M), `\pol` (π), `\disc` (γ),
  `\param`/`\bparam` (θ), `\freq` (μ), `\slack` (η), `\Lag` (𝓛), `\E`, `\defeq`, ... To change a
  symbol, change its macro. A new symbol gets a macro and an entry in the `<symbols>`
  glossary, keyed by the same spelling (`\bval_\pol :: ...`), which the hover definitions
  match. `test_article.py` fails on a symbol written without its macro, or an unused macro.

- Bare symbols are free variables; a subscript π marks what the policy determines
  (`δ_π`, `v_π`, `M_π`), and a star marks the optimum (`v*`, `π*`).
- `d` is a total derivative and `∂` a partial one. Entries are lowercase.
- Lagrangian: `𝓛 = δᵀr_π + (bᵀ + γδᵀP_π − δᵀ)λ`. Forward pass gives `δ_π`, backward pass `v_π`.
- `M_π = (I − γP_π)⁻¹` (successor representation), `q_λ` (one-step lookahead on λ),
  `e = r_π + γP_πλ − λ` (expected TD error), `μ` (state–action occupancy), `η` (slack).
