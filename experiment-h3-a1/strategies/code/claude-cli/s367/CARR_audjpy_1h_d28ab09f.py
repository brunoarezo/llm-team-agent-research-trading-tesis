import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 120, "int"),
    "n_retroceso": (5, 40, "int"),
    "retroceso_max": (0.2, 0.8, "float"),
    "n_atr": (5, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_tendencia, n_retroceso, retroceso_max, n_atr, hold_max):
    close = df["close"]

    sma_tendencia = close.rolling(n_tendencia, min_periods=n_tendencia).mean()

    max_retroceso = close.rolling(n_retroceso, min_periods=n_retroceso).max()
    min_retroceso = close.rolling(n_retroceso, min_periods=n_retroceso).min()
    rango_retroceso = (max_retroceso - min_retroceso).replace(0, np.nan)
    retroceso_frac = (max_retroceso - close) / rango_retroceso

    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_base = atr.rolling(n_atr * 4, min_periods=n_atr * 4).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["max_retroceso"] = max_retroceso
    out["retroceso_frac"] = retroceso_frac
    out["atr"] = atr
    out["atr_base"] = atr_base

    return out


def generate_signals(df, n_tendencia, n_retroceso, retroceso_max, n_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_tendencia, n_retroceso, retroceso_max, n_atr, hold_max)

    estructura_intacta = close > ind["sma_tendencia"]
    retroceso_superficial = ind["retroceso_frac"] < retroceso_max
    contraccion = ind["atr"] < ind["atr_base"]

    cond_entrada = (
        estructura_intacta & retroceso_superficial & contraccion
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    cond_arr = cond_entrada.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma_tendencia"].to_numpy()
    max_retroceso_arr = ind["max_retroceso"].to_numpy()

    in_position = False
    entry_idx = -1
    nivel_salida_alcista = np.nan

    for i in range(n):
        if in_position:
            barras_en_pos = i - entry_idx
            sma_val = sma_arr[i]
            salida_ruptura = (
                not np.isnan(nivel_salida_alcista)
                and close_arr[i] > nivel_salida_alcista
            )
            salida_estructura = (
                not np.isnan(sma_val) and close_arr[i] < sma_val
            )
            salida_tiempo = barras_en_pos >= hold_max

            if salida_ruptura or salida_estructura or salida_tiempo:
                exits[i] = True
                in_position = False
                entry_idx = -1
                nivel_salida_alcista = np.nan
        else:
            if cond_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                nivel_salida_alcista = max_retroceso_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits