.PHONY: install data experiments test run demo docker

install:
	pip install -r requirements.txt pytest

data:
	python scripts/data_gen.py

experiments:
	python scripts/run_experiments.py

test:
	pytest -q

run:
	python webapp/app.py

demo:
	python scripts/search.py "lost my black jansport backpack at waldo library on 10/03"

docker:
	docker build -t bronco-lost-found . && docker run -p 8000:8000 -v $$PWD/.data:/data bronco-lost-found
