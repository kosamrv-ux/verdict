.PHONY: install data train evaluate test lint demo

install:
	pip install -e ".[dev]"

data:
	python data/make_reviews.py --rows 3000

train:
	python -m src.train

evaluate:
	python -m src.evaluate

test:
	pytest

lint:
	ruff check .

demo:
	python -m src.predict "this laptop is fantastic" "terrible, broke in a day"
