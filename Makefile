.PHONY: portfolio-research fee-aware-small-account test

portfolio-research:
	python -m portfolio_research run-all --config config/development.yaml

fee-aware-small-account:
	python -m portfolio_research run-fee-aware --config config/fee_aware_small_account.yaml

test:
	pytest -q
