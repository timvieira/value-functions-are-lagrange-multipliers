.PHONY: help test lint compare deploy dev clean

help:
	@echo "Usage: make <target>"
	@echo "  test      Run every check the article links to"
	@echo "  lint      Check the code with ruff"
	@echo "  compare   Print the saddle-point solver comparison"
	@echo "  dev       Build, watch and serve the article"
	@echo "  deploy    Test, then build and deploy to GitHub Pages"

test:
	python -m pytest -v

lint:
	ruff check .

compare:
	python saddle_lp.py

deploy: test
	blog deploy

dev:
	blog dev

clean:
	rm -rf __pycache__ .pytest_cache
