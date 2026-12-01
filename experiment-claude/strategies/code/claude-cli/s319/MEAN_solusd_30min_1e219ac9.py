import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_lookback": (10, 60, "int"),
    "k_desv": (1.0, 4.0, "float"),
    "m_barrido": (2, 10, "int"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_lookback, k_desv, m_barrido, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(n_lookback).mean()
    ret1 = close.pct_change()
    std_ret = ret1.rolling(n_lookback).std()

    lower_band = ma - k_desv * std_ret * close

    # retorno acumulado de las ultimas m_barrido barras cerradas
    ret_m = close.pct_change(m_barrido)

    # el minimo (mas negativo) retorno acumulado de m_barrido en la ventana de n_lookback barras
    min_ret_m = ret_m.rolling(n_lookback).min()
    es_minimo = ret_m <= min_ret_m

    # ATR simple de n_lookback barras (usando datos ya cerrados)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_lookback).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std_ret"] = std_ret
    out["lower_band"] = lower_band
    out["ret_m"] = ret_m
    out["min_ret_m"] = min_ret_m
    out["es_minimo"] = es_minimo.astype(float)
    out["atr"] = atr
    return out


def generate_signals(df, n_lookback, k_desv, m_barrido, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, n_lookback, k_desv, m_barrido, hold_max, stop_atr)

    ma = ind["ma"]
    lower_band = ind["lower_band"]
    ret_m = ind["ret_m"]
    min_ret_m = ind["min_ret_m"]
    atr = ind["atr"]

    valid = ma.notna() & lower_band.notna() & ret_m.notna() & min_ret_m.notna() & atr.notna()

    condicion_banda = close < lower_band
    condicion_barrido = ret_m <= min_ret_m

    entries = (condicion_banda & condicion_barrido & valid).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price_now = close_arr[i]
            ma_now = ma_arr[i]
            atr_entry = atr_arr_entry if not math.isnan(atr_arr_entry) else np.nan

            salir_media = (not math.isnan(ma_now)) and price_now > ma_now
            salir_tiempo = bars_in_trade >= hold_max
            salir_stop = (not math.isnan(atr_entry)) and (
                price_now < entry_price - stop_atr * atr_entry
            )

            if salir_media or salir_tiempo or salir_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            atr_arr_entry = atr_arr[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits