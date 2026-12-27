.PHONY: reproduce corpus run smoke mock clean

N ?= 150
PROFILE ?= balanced

## The target judges should use: regenerates every table with no GPU.
reproduce:
	python -m src.corpus --n $(N) --out data/corpus
	python eval.py --from-cache --corpus data/corpus

## Regenerate the corpus only (deterministic from seeds in the manifest).
corpus:
	python -m src.corpus --n $(N) --out data/corpus

## Live inference. Needs a GPU, HF_TOKEN, and accepted model-card conditions.
run:
	python eval.py --run --corpus data/corpus --profile $(PROFILE)

## 10 pages, live. Use this first to confirm the model loads.
smoke:
	python -m src.corpus --n 8 --out data/smoke
	python eval.py --run --corpus data/smoke --profile fast

## No GPU, no weights: proves the harness itself works.
mock:
	python eval.py --mock --corpus data/corpus

clean:
	rm -rf results/*.json results/*.txt data/smoke
