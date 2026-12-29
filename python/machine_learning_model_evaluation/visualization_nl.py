# Copyright (c) 2026 Freek van den Berg
"""Nederlandstalige visualisaties; gebruikt dezelfde berekeningen als Engels."""

from visualization import Visualization as _Visualization


class Visualization(_Visualization):
    """Genereer alle grafieken met Nederlandse titels, assen en annotaties."""

    def __init__(self, dataset, evaluation, output_dir="results"):
        super().__init__(
            dataset, evaluation, output_dir=output_dir, language="nl"
        )
