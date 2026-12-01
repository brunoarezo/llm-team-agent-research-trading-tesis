import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_range": (10, 60, "int"),
    "m_ma": (10, 60, "int"),
    "umbral_alto": (0.55, 0.90, "float"),
    "umbral_salida": (0.20, 0.55, "float"),
}


def indicators(df, n_range, m_ma, umbral_alto, umbral_salida):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    roll_max = high.rolling(n_range, min_periods=n_range).max()
    roll_min = low.rolling(n_range, min_periods=n_range).min()
    rango = roll_max - roll_min
    rango_seguro = rango.replace(0, np.nan)

    p = (close - roll_min) / rango_seguro

    ma_m = close.rolling(m_ma, min_periods=m_ma).mean()

    actividad_mediana = volume.rolling(n_range, min_periods=n_range).median()

    out = pd.DataFrame(index=df.index)
    out["p"] = p
    out["ma_m"] = ma_m
    out["actividad"] = volume
    out["actividad_mediana"] = actividad_mediana
    out["umbral_alto"] = umbral_alto
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df, n_range, m_ma, umbral_alto, umbral_salida):
    ind = indicators(df, n_range, m_ma, umbral_alto, umbral_salida)

    p = ind["p"]
    ma_m = ind["ma_m"]
    actividad = ind["actividad"]
    actividad_mediana = ind["actividad_mediana"]
    close = df["close"]

    valid = p.notna() & ma_m.notna() & actividad_mediana.notna()

    entries = (
        valid
        & (p > umbral_alto)
        & (close > ma_m)
        & (actividad < actividad_mediana)
    )

    exits = valid & ((p < umbral_salida) | (close < ma_m))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits