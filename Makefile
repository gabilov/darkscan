.PHONY: install train evaluate test lint app

install:
	pip install -e ".[app,dev]"

train:
	darkscan train

evaluate:
	darkscan evaluate

test:
	pytest -q

lint:
	ruff check src tests app && ruff format --check src tests app

app:
	streamlit run app/streamlit_app.py
