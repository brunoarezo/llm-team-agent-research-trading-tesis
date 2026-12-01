import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "n_med": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ret, n_atr, k_atr, n_med, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # ATR (Wilder-style true range, media móvil simple sobre n_atr barras)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Retorno en unidades de ATR entre el cierre de hace n_ret barras y el cierre anterior
    close_n_ago = close.shift(1 + n_ret)
    drop_atr = (close_n_ago - prev_close) / atr

    # Volumen de tics acumulado en las n_ret barras previas a la barra actual
    vol_sum = volume.rolling(n_ret, min_periods=n_ret).sum().shift(1)
    vol_sum_median = vol_sum.rolling(n_med, min_periods=n_med).median()

    # VWAP de rango: precio medio ponderado por volumen de las n_ret barras
    # previas a la entrada (usa solo barras ya cerradas)
    typical_price = (high + low + close) / 3.0
    pv = typical_price * volume
    pv_sum = pv.rolling(n_ret, min_periods=n_ret).sum().shift(1)
    vwap_range = pv_sum / vol_sum

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_atr"] = drop_atr
    out["vol_sum"] = vol_sum
    out["vol_sum_median"] = vol_sum_median
    out["vwap_range"] = vwap_range
    return out


def generate_signals(df, n_ret, n_atr, k_atr, n_med, hold_max):
    close = df["close"]
    ind = indicators(df, n_ret, n_atr, k_atr, n_med, hold_max)

    drop_condition = ind["drop_atr"] > k_atr
    low_activity_condition = ind["vol_sum"] < ind["vol_sum_median"]

    entry_signal = (drop_condition & low_activity_condition).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    target_vwap = np.nan

    close_vals = close.values
    vwap_vals = ind["vwap_range"].values
    entry_vals = entry_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False
            if not math.isnan(target_vwap) and close_vals[i] >= target_vwap:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                target_vwap = np.nan
        else:
            if entry_vals[i] and not math.isnan(vwap_vals[i]):
                entries_arr[i] = True
                in_position = True
                bars_held = 0
                target_vwap = vwap_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits