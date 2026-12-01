import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (3, 12, "int"),
    "n_larga": (30, 120, "int"),
    "pct_umbral": (0.05, 0.35, "float"),
    "median_mult": (0.8, 1.3, "float"),
    "hold_max": (5, 40, "int"),
}


def _realized_range(df):
    return (df["high"] - df["low"]) / df["close"]


def indicators(df, n_corta, n_larga, pct_umbral, median_mult, hold_max):
    n_corta = int(n_corta)
    n_larga = int(n_larga)
    hold_max = int(hold_max)

    rng = _realized_range(df)

    rango_corto = rng.rolling(n_corta, min_periods=n_corta).mean()
    rango_largo_mediana = rng.rolling(n_larga, min_periods=n_larga).median()
    umbral_bajo = rng.rolling(n_larga, min_periods=n_larga).quantile(pct_umbral)

    posicion_en_rango = (df["close"] - df["low"]) / (df["high"] - df["low"])
    posicion_en_rango = posicion_en_rango.replace([np.inf, -np.inf], np.nan)

    compresion = rango_corto < umbral_bajo
    expansion = rango_corto > (rango_largo_mediana * median_mult)

    out = pd.DataFrame(
        {
            "rango_corto": rango_corto,
            "rango_largo_mediana": rango_largo_mediana,
            "umbral_bajo": umbral_bajo,
            "posicion_en_rango": posicion_en_rango,
            "compresion": compresion.astype(float),
            "expansion": expansion.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_corta, n_larga, pct_umbral, median_mult, hold_max):
    n_corta = int(n_corta)
    n_larga = int(n_larga)
    hold_max = int(hold_max)

    ind = indicators(df, n_corta, n_larga, pct_umbral, median_mult, hold_max)

    compresion = ind["compresion"].fillna(0).astype(bool)
    expansion = ind["expansion"].fillna(0).astype(bool)
    cierre_fuerte = ind["posicion_en_rango"] > 0.5

    entries_raw = compresion & cierre_fuerte

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_raw_vals = entries_raw.to_numpy()
    expansion_vals = expansion.to_numpy()

    entries_vals = np.zeros(n, dtype=bool)
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                bars_in_position = 0
                entries_vals[i] = True
        else:
            bars_in_position += 1
            if expansion_vals[i] or bars_in_position >= hold_max:
                exits_vals[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_vals, index=df.index)
    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits