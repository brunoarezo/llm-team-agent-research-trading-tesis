import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (30, 100, "int"),
    "eficiencia_min": (0.2, 0.6, "float"),
}


def indicators(df, n_rapida, n_lenta, eficiencia_min):
    close = df["close"]

    sma_rapida = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    sma_lenta = close.rolling(window=n_lenta, min_periods=n_lenta).mean()

    # Eficiencia de trayectoria sobre las ultimas n_rapida barras:
    # desplazamiento neto / recorrido total acumulado (solo datos pasados y actuales).
    desplazamiento_neto = (close - close.shift(n_rapida)).abs()
    recorrido_total = close.diff().abs().rolling(window=n_rapida, min_periods=n_rapida).sum()

    eficiencia = desplazamiento_neto / recorrido_total.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["eficiencia"] = eficiencia
    return out


def generate_signals(df, n_rapida, n_lenta, eficiencia_min):
    ind = indicators(df, n_rapida, n_lenta, eficiencia_min)
    close = df["close"]

    sma_rapida = ind["sma_rapida"]
    sma_lenta = ind["sma_lenta"]
    eficiencia = ind["eficiencia"]

    tendencia_alcista = (close > sma_lenta) & (sma_rapida > sma_lenta)
    movimiento_direccional = eficiencia > eficiencia_min

    entries = (tendencia_alcista & movimiento_direccional).fillna(False)

    ruptura_media = close < sma_rapida
    se_vuelve_ruido = eficiencia < (eficiencia_min / 2.0)

    exits = (ruptura_media | se_vuelve_ruido).fillna(False)

    return entries, exits