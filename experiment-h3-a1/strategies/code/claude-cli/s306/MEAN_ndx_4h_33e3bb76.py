import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_n": (3, 15, "int"),
    "atr_n": (7, 30, "int"),
    "umbral_atr": (1.0, 4.0, "float"),
    "filtro_n": (50, 250, "int"),
    "salida_atr": (0.5, 3.0, "float"),
}


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, caida_n, atr_n, umbral_atr, filtro_n, salida_atr):
    close = df["close"]

    atr = _atr(df, atr_n)
    variacion = close - close.shift(caida_n)
    variacion_norm = variacion / atr
    sma_filtro = close.rolling(filtro_n, min_periods=filtro_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["variacion"] = variacion
    out["variacion_norm_atr"] = variacion_norm
    out["sma_filtro"] = sma_filtro
    out["umbral_atr"] = umbral_atr
    out["salida_atr"] = salida_atr
    return out


def generate_signals(df, caida_n, atr_n, umbral_atr, filtro_n, salida_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, caida_n, atr_n, umbral_atr, filtro_n, salida_atr)
    variacion_norm = ind["variacion_norm_atr"]
    atr = ind["atr"]
    sma_filtro = ind["sma_filtro"]

    condicion_entrada = (variacion_norm < -umbral_atr) & (close > sma_filtro)
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max = max(int(round(2 * caida_n)), 5)

    close_vals = close.values
    atr_vals = atr.values
    cond_vals = condicion_entrada.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
        else:
            objetivo = entry_price + salida_atr * entry_atr
            tiempo_excedido = (i - entry_idx) >= hold_max
            if close_vals[i] > objetivo or tiempo_excedido:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits