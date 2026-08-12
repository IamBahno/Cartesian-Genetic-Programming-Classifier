# need older python for teh hal-cgp
PYTHON = python3.7
VENV = venv
PIP = $(VENV)/bin/pip
PY = $(VENV)/bin/python

.PHONY: all venv install run clean

all: install

venv:
	$(PYTHON) -m venv $(VENV)

install: venv
	$(PIP) install hal-cgp pandas matplotlib scikit-learn

run:
	$(PY) binary_cgp.py

clean:
	rm -rf $(VENV)
	rm -rf __pycache__