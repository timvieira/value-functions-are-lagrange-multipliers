"""The article's Code section quotes test_value_functions.py: check the quotes are current."""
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
