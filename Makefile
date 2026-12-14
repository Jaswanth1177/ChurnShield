.PHONY: install db all pipeline test crosscheck study api dashboard up down results
export PYTHONPATH := src

install:        ## install Python dependencies (incl. EconML + CausalML)
	pip install -r requirements.txt
db:             ## start PostgreSQL in Docker
	docker compose up -d db
all: db pipeline   ## database + full pipeline + tests; everything is saved under ./reports
pipeline:       ## raw CSV -> models -> reports (figures, tables, RESULTS.md) -> tests (TEST_REPORT.md)
	python -m churnshield.pipeline run-all
test:           ## run the test-suite and save reports/TEST_REPORT.md, test_results.xml, coverage.xml
	python -m churnshield.pipeline test-report
crosscheck:     ## re-run only the EconML/CausalML cross-check
	python -m churnshield.pipeline crosscheck
study:          ## MILP vs greedy under contact caps / ROI floors
	python scripts/constraint_study.py
results:        ## print the saved results summary
	@cat reports/RESULTS.md
api:            ## FastAPI on :8000 (docs at /docs)
	uvicorn churnshield.api.main:app --reload --port 8000
dashboard:      ## Streamlit on :8501
	streamlit run src/churnshield/dashboard/app.py
up:             ## whole stack in Docker
	docker compose up --build
down:
	docker compose down
