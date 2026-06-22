.PHONY: portfolio-research test

portfolio-research:
	python -m portfolio_research run-all --config config/development.yaml

test:
	pytest -q
