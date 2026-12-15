"""Checks on the article itself: its quotes of the code are current, and its math uses its macros."""
import re
from pathlib import Path

HERE = Path(__file__).parent


def test_code_section_quotes_the_source():
    post = (HERE / "content/value-functions-are-not-just-expected-returns.md").read_text()
    source = (HERE / "test_value_functions.py").read_text()
    code = post[post.index("\n## Code\n"):]
    blocks = re.findall(r"```python\n(.*?)```", code, re.S)
    assert len(blocks) == 2
    for block in blocks:
        assert block in source, block[:80]


# Symbols that the macros name: write \\val, not v; \\pol, not \\pi; \\bval, not \\mathbf{v}.
CONCEPT_LETTERS = "vqrbPpMJTgh"
CONCEPT_COMMANDS = ["pi", "gamma", "theta", "lambda", "delta", "mu", "eta", "tau", "phi", "Phi", "Psi"]


def test_math_uses_the_macros():
    """Every symbol is written through a macro from the <macros> block (\\val, \\bval, \\occ,
    \\pol, ...), so it is spelled one way and can be renamed in one place; every macro is used."""
    post = (HERE / "content/value-functions-are-not-just-expected-returns.md").read_text()
    macros = re.search(r"<macros>(.*?)</macros>", post, re.S).group(1)
    rest = re.sub(r"```.*?```", "", post[post.index("</macros>"):], flags=re.S)
    keys = re.findall(r"^(.+?) :: ", rest, re.M)
    math = keys + re.findall(r"\$\$(.+?)\$\$|\$(.+?)\$", rest, re.S)
    math = [m if isinstance(m, str) else m[0] or m[1] for m in math]
    raw = set()
    for m in math:
        m = re.sub(r"\\(?:text|mathrm|operatorname|begin|end)\{[^{}]*\}", "", m)
        raw.update(re.findall(r"\\(?:mathbf|boldsymbol|mathbb|mathcal|bm)\{[^}]*\}", m))
        raw.update(re.findall(rf"\\(?:{'|'.join(CONCEPT_COMMANDS)})(?![A-Za-z])", m))
        m = re.sub(r"\\[A-Za-z]+", " ", m)
        raw.update(re.findall(rf"(?<![A-Za-z])[{CONCEPT_LETTERS}](?![A-Za-z])", m))
    assert not raw, f"write these with a macro: {sorted(raw)}"
    for name in re.findall(r"\\newcommand\{\\(\w+)\}", macros):
        assert re.search(rf"\\{name}(?![A-Za-z])", rest), f"unused macro \\{name}"
