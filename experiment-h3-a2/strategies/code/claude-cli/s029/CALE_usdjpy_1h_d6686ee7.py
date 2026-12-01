import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (50, 150, "int"),
    "empuje_std": (0.4, 1.2, "float"),
    "atr_period": (20, 80, "int"),
    "atr_mult_filtro": (1.5, 3.5, "float"),
    "atr_mult_stop": (0.7, 2.0, "float"),
}


def indicators(df, vol_lookback, empuje_std, atr_period, atr_mult_filtro, atr_mult_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    ret = close.pct_change()
    ret_std = ret.rolling(vol_lookback).std()

    prev_ret = ret.shift(1)
    prev_close = close.shift(1)
    prev_open = open_.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    prev_range = prev_high - prev_low
    prev_midpoint = (prev_high + prev_low) / 2.0

    prev_tr = pd.concat(
        [
            (prev_high - prev_low),
            (prev_high - prev_close.shift(1)).abs(),
            (prev_low - prev_close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = prev_tr.rolling(atr_period).mean()

    umbral_empuje = empuje_std * ret_std.shift(1)

    empuje_bajista = prev_ret <= -umbral_empuje
    cierre_sobre_medio = close > ((high + low) / 2.0)
    rango_actual = high - low
    filtro_rango = rango_actual <= (atr_mult_filtro * atr)

    caida_prev = prev_open - prev_close
    recuperacion_total = close >= prev_open

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["prev_ret"] = prev_ret
    out["prev_range"] = prev_range
    out["prev_midpoint"] = prev_midpoint
    out["atr"] = atr
    out["umbral_empuje"] = umbral_empuje
    out["empuje_bajista"] = empuje_bajista.astype(float)
    out["cierre_sobre_medio"] = cierre_sobre_medio.astype(float)
    out["rango_actual"] = rango_actual
    out["filtro_rango"] = filtro_rango.astype(float)
    out["caida_prev"] = caida_prev
    out["recuperacion_total"] = recuperacion_total.astype(float)
    out["atr_mult_stop"] = atr_mult_stop

    return out


def generate_signals(df, vol_lookback, empuje_std, atr_period, atr_mult_filtro, atr_mult_stop):
    ind = indicators(df, vol_lookback, empuje_std, atr_period, atr_mult_filtro, atr_mult_stop)
    close = df["close"]
    open_ = df["open"]

    entries = (
        ind["empuje_bajista"].astype(bool)
        & ind["cierre_sobre_medio"].astype(bool)
        & ind["filtro_rango"].astype(bool)
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_price = np.nan
    caida_objetivo = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    caida_prev_arr = ind["caida_prev"].to_numpy()

    exits_list = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_recovery = close_arr[i] >= (entry_price - caida_objetivo) if not np.isnan(caida_objetivo) else False
            hit_stop = (not np.isnan(stop_price)) and (close_arr[i] <= stop_price)
            hit_time = bars_held >= 3

            if hit_recovery or hit_stop or hit_time:
                exits_list[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_price = np.nan
                caida_objetivo = np.nan
                continue

        if (not in_position) and entries_arr[i] and not np.isnan(atr_arr[i]):
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]
            stop_price = entry_price - atr_mult_stop * atr_arr[i]
            caida_objetivo = caida_prev_arr[i] if not np.isnan(caida_prev_arr[i]) else 0.0

    exits = pd.Series(exits_list, index=df.index)
    entries = entries & (~exits)

    return entries.fillna(False), exits.fillna(False)