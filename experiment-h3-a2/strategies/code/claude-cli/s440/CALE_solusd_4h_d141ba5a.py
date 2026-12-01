import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "funding_hours_mode": (0, 2, "int"),   # 0:[0,8,16] 1:[0,16] 2:[8]
    "flush_z": (0.5, 3.0, "float"),
    "vol_win": (20, 150, "int"),
    "hold_bars": (1, 6, "int"),
    "take_z": (0.5, 3.0, "float"),
}


def _funding_hours(funding_hours_mode):
    if funding_hours_mode == 0:
        return (0, 8, 16)
    elif funding_hours_mode == 1:
        return (0, 16)
    else:
        return (8,)


def indicators(df, funding_hours_mode, flush_z, vol_win, hold_bars, take_z):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    # retorno de la ventana de funding que acaba de cerrar: las 2 barras previas
    # (barra actual - 1) y (barra actual - 2), es decir close[t-2] -> close[t]
    # se usa shift(1) para que, evaluado en la barra t (la posterior al sello),
    # la ventana de funding sea estrictamente [t-2, t-1] -> t-1 cerrado antes de t.
    r_window = np.log(close.shift(1) / close.shift(3))

    # volatilidad de retornos de 2 barras, sobre vol_win barras, conocida hasta t-1
    ret2 = np.log(close / close.shift(2))
    s = ret2.shift(1).rolling(vol_win, min_periods=max(5, vol_win // 3)).std()

    # volumen acumulado de las 2 barras previas a la actual (la ventana de expulsion)
    vol_2bar_prev = (volume.shift(1) + volume.shift(2))
    vol_median = vol_2bar_prev.rolling(vol_win, min_periods=max(5, vol_win // 3)).median()

    # minimo de las 2 barras de la expulsion (barras t-1, t-2), conocido en t
    flush_low = pd.concat([df["low"].shift(1), df["low"].shift(2)], axis=1).min(axis=1)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["r_window"] = r_window
    out["s"] = s
    out["vol_2bar_prev"] = vol_2bar_prev
    out["vol_median"] = vol_median
    out["flush_low"] = flush_low
    out["flush_threshold"] = -flush_z * s
    return out


def generate_signals(df, funding_hours_mode, flush_z, vol_win, hold_bars, take_z):
    ind = indicators(df, funding_hours_mode, flush_z, vol_win, hold_bars, take_z)
    hours = _funding_hours(funding_hours_mode)

    idx_hour = df.index.hour
    is_settlement_bar = pd.Series(np.isin(idx_hour, hours), index=df.index)

    flush_condition = ind["r_window"] < ind["flush_threshold"]
    volume_condition = ind["vol_2bar_prev"] > ind["vol_median"]

    valid = ind["s"].notna() & ind["vol_median"].notna() & ind["flush_low"].notna()

    entries = is_settlement_bar & flush_condition & volume_condition & valid
    entries = entries.fillna(False)

    close = df["close"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    flush_low_at_entry = np.nan
    bars_in_trade = 0
    in_position = False

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    flush_low_arr = ind["flush_low"].to_numpy()
    s_arr = ind["s"].to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            cum_ret = math.log(close_arr[i] / entry_price) if entry_price > 0 and close_arr[i] > 0 else 0.0
            take_profit_hit = (not math.isnan(s_arr[i])) and cum_ret > take_z * s_arr[i]
            stop_hit = close_arr[i] < flush_low_at_entry if not math.isnan(flush_low_at_entry) else False
            time_hit = bars_in_trade >= hold_bars

            if take_profit_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                flush_low_at_entry = np.nan
                bars_in_trade = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            flush_low_at_entry = flush_low_arr[i]
            bars_in_trade = 0

    return entries, exits