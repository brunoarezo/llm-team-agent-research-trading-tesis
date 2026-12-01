"""ML #1 — Market Regime Detector (HMM/GMM). Opcional, no crítico para la pregunta central.

Fuente: roadmap_tesis.md, sección 4 (ML #1). Implementación: Mes 7 del roadmap.
"""

import pandas as pd


def detect_regime(ohlcv_history: pd.DataFrame) -> str:
    """Devuelve "bull" | "bear" | "sideways"."""
    raise NotImplementedError
