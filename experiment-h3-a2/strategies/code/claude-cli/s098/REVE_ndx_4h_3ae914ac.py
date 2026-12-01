import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (20, 100, "int"),
    "k_umbral": (0.5, 2.5, "float"),
    "trend_lookback": (60, 250, "int"),
    "hold_max": (2, 16, "int"),
    "atr_mult": (0.5, 3.0, "float"),
}


def indicators(df, vol_lookback, k_umbral, trend_lookback, hold_max, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_lookback, min_periods=vol_lookback).std()
    z = ret / vol

    trend_ma = close.rolling(trend_lookback, min_periods=trend_lookback).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    umbral_dinamico = -k_umbral

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["z"] = z
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["umbral"] = umbral_dinamico
    out["prev_close"] = prev_close
    return out


def generate_signals(df, vol_lookback, k_umbral, trend_lookback, hold_max, atr_mult):
    ind = indicators(df, vol_lookback, k_umbral, trend_lookback, hold_max, atr_mult)
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    caida_fuerte = ind["z"] <= -k_umbral
    regimen_alcista = close > ind["trend_ma"]

    entrada_cruda = caida_fuerte & regimen_alcista
    entrada_cruda = entrada_cruda.fillna(False)

    valid = ind["vol"].notna() & ind["trend_ma"].notna() & ind["atr"].notna()
    entrada_cruda = entrada_cruda & valid

    in_position = False
    entry_idx = -1
    nivel_recuperacion = np.nan
    stop_nivel = np.nan

    close_vals = close.values
    prev_close_vals = ind["prev_close"].values
    atr_vals = ind["atr"].values
    entrada_vals = entrada_cruda.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entrada_vals[i]:
                in_position = True
                entry_idx = i
                nivel_recuperacion = prev_close_vals[i]
                stop_nivel = close_vals[i] - atr_mult * atr_vals[i]
                entries_arr[i] = True
        else:
            barras_en_pos = i - entry_idx
            precio = close_vals[i]

            salir = False
            if not np.isnan(nivel_recuperacion) and precio >= nivel_recuperacion:
                salir = True
            if not np.isnan(stop_nivel) and precio <= stop_nivel:
                salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                nivel_recuperacion = np.nan
                stop_nivel = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits