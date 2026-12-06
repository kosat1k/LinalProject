"""
run_all.py — единая точка входа.

Запускает все расчёты, печатает отчёт и строит все графики.

    python src/run_all.py
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import experiments
import plots


def main():
    experiments.run_all(verbose=True)
    print()
    plots.run_all()
    print()
    print("Готово. Числа — в results/results.json, графики — в results/figures/")


if __name__ == "__main__":
    main()
