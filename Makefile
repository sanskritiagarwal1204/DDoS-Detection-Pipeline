setup:
	python -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

reproduce:
	python -m ddospipeline.cli train --zip "data/Ann (1).zip" --out artifacts --model lr
	python -m ddospipeline.cli eval --zip "data/Ann (1).zip" --out artifacts
	python -m ddospipeline.cli cv --zip "data/Ann (1).zip" --include "Data.csv,TestingData.csv" > artifacts/cv_demo_only_Data_and_Testing.json
