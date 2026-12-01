import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_lookback": (10, 40, "int"),
    "k_sigma": (0.5, 2.5, "float"),
    "atr_mult": (0.8, 1.6, "float"),
    "exit_frac": (0.3, 1.3, "float"),
    "hold_max": (3, 20, "int"),
}

_HORA_INI = 15        # inicio ventana de solape con apertura americana (hora de la barra)
_VENTANA_H = 3         # ancho de la ventana de solape en horas
_ATR_PERIOD = 14
_ATR_MEAN_PERIOD = 50
_STOP_ATR = 1.5        # stop de cola fijo en múltiplos de ATR(14)


def indicators(df, vol_lookback, k_sigma, atr_mult, exit_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    log_ret = np.log(close / prev_close)
    sigma = log_ret.rolling(vol_lookback, min_periods=vol_lookback).std(ddof=0)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / bar_range

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    atr_mean = atr.rolling(_ATR_MEAN_PERIOD, min_periods=_ATR_MEAN_PERIOD).mean()
    atr_ratio = atr / atr_mean

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["drop_threshold"] = -k_sigma * sigma
    out["close_pos"] = close_pos
    out["atr"] = atr
    out["atr_mean"] = atr_mean
    out["atr_ratio"] = atr_ratio
    out["regime_ok"] = (atr_ratio < atr_mult).astype(float)
    out["hour"] = hour
    return out


def generate_signals(df, vol_lookback, k_sigma, atr_mult, exit_frac, hold_max):
    ind = indicators(df, vol_lookback, k_sigma, atr_mult, exit_frac, hold_max)
    close = df["close"]
    prev_close = close.shift(1)

    in_window = (ind["hour"] >= _HORA_INI) & (ind["hour"] < _HORA_INI + _VENTANA_H)
    extreme_drop = ind["log_ret"] <= ind["drop_threshold"]
    bottom_close = ind["close_pos"] < 0.5
    regime_ok = ind["atr_ratio"] < atr_mult

    valid = (
        ind["sigma"].notna()
        & ind["atr"].notna()
        & ind["atr_mean"].notna()
        & ind["close_pos"].notna()
    )

    raw_entry = (in_window & extreme_drop & bottom_close & regime_ok & valid).values

    n = len(df)
    close_vals = close.values
    prev_close_vals = prev_close.values
    atr_vals = ind["atr"].values
    day_vals = df.index.date

    day_code = pd.factorize(day_vals)[0]
    is_last_bar_of_day = np.zeros(n, dtype=bool)
    if n > 0:
        is_last_bar_of_day[-1] = True
        if n > 1:
            is_last_bar_of_day[:-1] = day_code[:-1] != day_code[1:]

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_move = np.nan
    entry_atr = np.nan
    target_day_code = -1
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]

            stop_hit = c <= entry_price - _STOP_ATR * entry_atr
            target_hit = c >= entry_price + exit_frac * entry_move
            time_forced = bars_held >= hold_max
            session_forced = (day_code[i] > target_day_code) or (
                day_code[i] == target_day_code and is_last_bar_of_day[i]
            )

            if stop_hit or target_hit or time_forced or session_forced:
                exits[i] = True
                in_position = False
        else:
            if raw_entry[i]:
                move = prev_close_vals[i] - close_vals[i]
                if move > 0:
                    entries[i] = True
                    in_position = True
                    entry_price = close_vals[i]
                    entry_move = move
                    entry_atr = atr_vals[i]
                    target_day_code = day_code[i] + 1
                    bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits