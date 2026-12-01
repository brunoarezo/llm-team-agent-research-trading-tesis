import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 40, "int"),
    "exp_mult": (1.4, 2.6, "float"),
    "center_tol": (0.08, 0.30, "float"),
    "trend_n": (10, 60, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n_rango, exp_mult, center_tol, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    media_rango = rango.shift(1).rolling(window=n_rango, min_periods=n_rango).mean()

    denom = (high - low).replace(0.0, np.nan)
    pos_cierre = (close - low) / denom

    media_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    expansion = rango / media_rango
    dist_centro = (pos_cierre - 0.5).abs()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["expansion"] = expansion
    out["pos_cierre"] = pos_cierre
    out["dist_centro"] = dist_centro
    out["media_trend"] = media_trend
    return out


def generate_signals(df, n_rango, exp_mult, center_tol, trend_n, hold_max):
    ind = indicators(df, n_rango, exp_mult, center_tol, trend_n, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_expansion = ind["expansion"] >= exp_mult
    cond_centro = ind["dist_centro"] <= center_tol
    cond_trend = close < ind["media_trend"]

    valid = ind["media_rango"].notna() & ind["media_trend"].notna() & ind["pos_cierre"].notna()

    señal_entrada = valid & cond_expansion & cond_centro & cond_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    high_señal = np.nan
    low_señal = np.nan

    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    señal_vals = señal_entrada.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            salir = False

            if close_vals[i] > high_señal:
                salir = True
            elif close_vals[i] < low_señal:
                salir = True
            elif barras_transcurridas >= hold_max:
                salir = True

            if salir:
                exits_arr[i] = True
                en_posicion = False
                barra_entrada = -1
                high_señal = np.nan
                low_señal = np.nan
                continue

        if not en_posicion and señal_vals[i]:
            entries_arr[i] = True
            en_posicion = True
            barra_entrada = i
            high_señal = high_vals[i]
            low_señal = low_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits