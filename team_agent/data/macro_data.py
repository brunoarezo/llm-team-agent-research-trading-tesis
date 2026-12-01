"""Datos macro (Fed, CPI, tasas, curva de rendimiento) vía FRED.

Usado por ML #1 (Market Regime Detector) y como inspiración para el
Researcher. Fuente: roadmap_tesis.md, sección 11 (stack). Implementación:
Mes 7 del roadmap.
"""

import pandas as pd


def load_fred_series(series_id: str, start: str, end: str) -> pd.DataFrame:
    raise NotImplementedError
