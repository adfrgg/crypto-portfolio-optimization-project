.PHONY: portfolio-research fee-aware-small-account audit-fee-aware test

portfolio-research:
	python -m portfolio_research run-all --config config/development.yaml

fee-aware-small-account:
	python -m portfolio_research run-fee-aware --config config/fee_aware_small_account.yaml

audit-fee-aware:
	python -m portfolio_research run-fee-aware-audit --config config/audit_fee_aware.yaml

test:
	pytest -q
