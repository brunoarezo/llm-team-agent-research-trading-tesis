import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q_lvl": (0.70, 0.96, "float"),
    "hold_max": (2, 8, "int"),
}

_WINDOW = 24
_LOOKBACK = 300
_MIN_HIST = _LOOKBACK + _WINDOW  # 324


def _broker_hour(idx):
    return pd.Series(idx, index=idx).apply(lambda ts: ts.hour)


def _window_vwap(close, volume, window):
    pv = (close * volume).rolling(window=window, min_periods=window).sum()
    vv = volume.rolling(window=window, min_periods=window).sum()
    return pv / vv


def indicators(df, q_lvl, hold_max):
    close = df["close"]
    volume = df["volume"]

    hours = pd.Series(df.index, index=df.index).apply(lambda ts: ts.hour)
    ny_mask = hours.isin([16, 20]).astype(float)

    ny_vol = (volume * ny_mask).rolling(window=_WINDOW, min_periods=_WINDOW).sum()
    tot_vol = volume.rolling(window=_WINDOW, min_periods=_WINDOW).sum()
    u_ny = ny_vol / tot_vol

    vwap_w = _window_vwap(close, volume, _WINDOW)

    # cuantil q_lvl de u_ny sobre las 300 barras anteriores, excluyendo la barra actual
    u_ny_shift = u_ny.shift(1)
    q_u = u_ny_shift.rolling(window=_LOOKBACK, min_periods=_LOOKBACK).quantile(q_lvl)

    hist_count = pd.Series(np.arange(len(df)), index=df.index)
    enough_history = hist_count >= _MIN_HIST

    out = pd.DataFrame(index=df.index)
    out["vwap_w"] = vwap_w
    out["u_ny"] = u_ny
    out["q_u"] = q_u
    out["close_over_vwap"] = (close > vwap_w).astype(float)
    out["u_ny_over_q"] = (u_ny >= q_u).astype(float)
    out["hours"] = hours.astype(float)
    out["enough_history"] = enough_history.astype(float)
    return out


def generate_signals(df, q_lvl, hold_max):
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, q_lvl, hold_max)
    vwap_w = ind["vwap_w"]
    u_ny = ind["u_ny"]
    q_u = ind["q_u"]
    hours = ind["hours"]
    enough_history = ind["enough_history"].astype(bool)

    operable = (hours != 0)

    cond_price = close > vwap_w
    cond_activity = u_ny >= q_u

    entry_signal = (
        cond_price
        & cond_activity
        & operable
        & enough_history
        & vwap_w.notna()
        & q_u.notna()
        & u_ny.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = close.values
    vwap_arr = vwap_w.values
    hours_arr = hours.values
    entry_sig_arr = entry_signal.values
    operable_arr = operable.values

    in_position = False
    entry_idx = -1
    bars_held = 0

    for t in range(n):
        if not in_position:
            if entry_sig_arr[t]:
                entries.iat[t] = True
                in_position = True
                entry_idx = t
                bars_held = 0
        else:
            bars_held = t - entry_idx
            if not operable_arr[t]:
                continue
            time_exit = bars_held >= hold_max
            vwap_exit = (
                not np.isnan(vwap_arr[t]) and close_arr[t] < vwap_arr[t]
            )
            if time_exit or vwap_exit:
                exits.iat[t] = True
                in_position = False
                entry_idx = -1

    return entries, exits