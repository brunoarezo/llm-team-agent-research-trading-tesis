import pandas as pd
import numpy as np

# Convenciones horarias (hora UTC del índice, barras de 2h alineadas a horas pares):
# apertura de la sesión americana ~14:00 UTC, cierre ~22:00 UTC,
# apertura de Londres ~08:00 UTC del día siguiente.
HORA_APERTURA_AM = 14
HORA_CIERRE_AM = 22

PARAM_SPACE = {
    "ret_umbral": (0.001, 0.02, "float"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (0.7, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, ret_umbral, atr_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_short = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_long = tr.rolling(window=4 * atr_n, min_periods=4 * atr_n).mean()

    bars_sesion = max(1, (HORA_CIERRE_AM - HORA_APERTURA_AM) // 2)
    ret_sesion = close / close.shift(bars_sesion) - 1

    es_hora_cierre = (df.index.hour == HORA_CIERRE_AM).astype(float)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["ret_sesion"] = ret_sesion
    out["es_hora_cierre"] = es_hora_cierre
    out["atr_ratio"] = atr_short / atr_long
    return out


def generate_signals(df, ret_umbral, atr_n, atr_mult, hold_bars):
    ind = indicators(df, ret_umbral, atr_n, atr_mult, hold_bars)

    es_hora_cierre = pd.Series(df.index.hour == HORA_CIERRE_AM, index=df.index)
    retroceso = ind["ret_sesion"] < -ret_umbral
    atr_controlado = ind["atr_short"] <= (atr_mult * ind["atr_long"])

    entries = (es_hora_cierre & retroceso & atr_controlado).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits