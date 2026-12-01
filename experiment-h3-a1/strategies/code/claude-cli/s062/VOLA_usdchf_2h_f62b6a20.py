import pandas as pd
import numpy as np

PARAM_SPACE = {
    "v": (5, 30, "int"),          # ventana del rango verdadero medio (ATR)
    "w": (50, 300, "int"),        # ventana de la distribución reciente de ATR_v
    "p": (0.05, 0.35, "float"),   # percentil inferior que define contracción extrema
    "m": (10, 100, "int"),        # media móvil de tendencia (filtro alcista)
    "hold_max": (5, 60, "int"),   # barras máximas en posición
}


def indicators(df, v, w, p, m, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (True Range) por barra
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR_v: rango verdadero medio de las últimas v barras
    atr = tr.rolling(window=v, min_periods=v).mean()

    # Percentil (rango-percentil causal) de ATR_v dentro de su propia
    # distribución de las últimas w barras (incluye la barra actual,
    # nunca barras futuras)
    def _pct_rank(x):
        current = x[-1]
        return np.sum(x <= current) / len(x)

    atr_pct = atr.rolling(window=w, min_periods=w).apply(_pct_rank, raw=True)

    # Mediana de ATR_v en la misma ventana, usada como umbral de salida
    atr_median = atr.rolling(window=w, min_periods=w).median()

    # Media móvil de tendencia
    ma = close.rolling(window=m, min_periods=m).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["atr_median"] = atr_median
    out["ma"] = ma
    return out


def generate_signals(df, v, w, p, m, hold_max):
    ind = indicators(df, v, w, p, m, hold_max)
    close = df["close"]

    atr = ind["atr"]
    atr_pct = ind["atr_pct"]
    atr_median = ind["atr_median"]
    ma = ind["ma"]

    # Condición de entrada evaluada sobre la barra cerrada: contracción
    # extrema de volatilidad + cierre por encima de la media móvil
    contraction = atr_pct <= p
    above_ma = close > ma
    raw_entry = (contraction & above_ma).fillna(False)

    # Condición de salida por normalización de volatilidad
    raw_exit_vol = (atr > atr_median).fillna(False)

    # Desplazamiento de una barra: la decisión se toma con la última
    # barra cerrada y se materializa en la barra siguiente
    entry_signal = raw_entry.shift(1).fillna(False).astype(bool)
    exit_vol_signal = raw_exit_vol.shift(1).fillna(False).astype(bool)

    entry_arr = entry_signal.to_numpy()
    exit_vol_arr = exit_vol_signal.to_numpy()
    n = len(df)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vol_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits