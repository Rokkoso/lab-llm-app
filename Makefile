.PHONY: install test evals run chat docker
install:
	pip install -r requirements-dev.txt
test:
	python -m pytest -q
evals:
	python -m evals.run_evals
run:
	uvicorn app.api:app --reload --port 8000
chat:
	python -m app.cli
docker:
	docker build -t lab-llm-app . && docker run --rm -p 8000:8000 --env-file .env lab-llm-app
