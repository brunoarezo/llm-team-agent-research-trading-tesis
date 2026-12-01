import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (30, 120, "int"),
    "ma_corto": (10, 40, "int"),
    "n_pullback": (2, 4, "int"),
    "max_caida_mult": (1.5, 4.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, ma_largo, ma_corto, n_pullback, max_caida_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma_larga = close.rolling(ma_largo).mean()
    ma_larga_prev = ma_larga.shift(ma_largo)
    pendiente_positiva = (ma_larga - ma_larga_prev)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_corto = tr.rolling(ma_corto).mean()

    max_corto = high.rolling(ma_corto).max()
    # máximo de las ma_corto barras PREVIAS a la actual (excluyendo la actual)
    max_corto_prev = max_corto.shift(1)

    caida_desde_max = max_corto_prev - close

    caida_ratio = caida_desde_max / atr_corto

    def es_retroceso(closes_window):
        vals = closes_window.values
        for i in range(1, len(vals)):
            if not (vals[i] < vals[i - 1]):
                return 0.0
        return 1.0

    retroceso_flag = close.rolling(n_pullback).apply(es_retroceso, raw=False)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["pendiente_ma_larga"] = pendiente_positiva
    out["atr_corto"] = atr_corto
    out["max_corto_prev"] = max_corto_prev
    out["caida_desde_max"] = caida_desde_max
    out["caida_ratio"] = caida_ratio
    out["retroceso_flag"] = retroceso_flag
    return out


def generate_signals(df, ma_largo, ma_corto, n_pullback, max_caida_mult, hold_max):
    close = df["close"]
    ind = indicators(df, ma_largo, ma_corto, n_pullback, max_caida_mult, hold_max)

    regimen_alcista = (close > ind["ma_larga"]) & (ind["pendiente_ma_larga"] > 0)
    retroceso_ok = ind["retroceso_flag"] == 1.0
    caida_proporcionada = (ind["caida_ratio"] >= 0.5) & (ind["caida_ratio"] <= max_caida_mult)

    entry_signal = regimen_alcista & retroceso_ok & caida_proporcionada
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_corto_prev_arr = ind["max_corto_prev"].values
    ma_larga_arr = ind["ma_larga"].values
    close_arr = close.values
    entry_signal_arr = entry_signal.values

    in_position = False
    bars_held = 0
    max_corto_ref = np.nan
    i = 0
    while i < n:
        if not in_position:
            if entry_signal_arr[i] and i + 1 < n:
                entries.iloc[i + 1] = True
                in_position = True
                bars_held = 0
                max_corto_ref = max_corto_prev_arr[i]
                i += 1
                continue
        else:
            bars_held += 1
            reanudacion = (not np.isnan(max_corto_ref)) and (close_arr[i] > max_corto_ref)
            tiempo_max = bars_held >= hold_max
            regimen_roto = (not np.isnan(ma_larga_arr[i])) and (close_arr[i] < ma_larga_arr[i])
            if reanudacion or tiempo_max or regimen_roto:
                exits.iloc[i] = True
                in_position = False
                max_corto_ref = np.nan
        i += 1

    return entries, exits