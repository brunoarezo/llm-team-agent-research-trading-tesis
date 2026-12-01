import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "target_dow": (0, 4, "int"),
    "hold_bars": (2, 12, "int"),
    "lookback_w": (15, 45, "int"),
    "ext_mult": (0.5, 3.0, "float"),
    "stop_mult": (1.0, 4.0, "float"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return atr


def indicators(df, target_dow, hold_bars, lookback_w, ext_mult, stop_mult):
    atr20 = _atr(df, 20)

    dow = df.index.dayofweek.to_series(index=df.index)
    is_target_dow = (dow == target_dow)

    # marca la primera barra de cada dia (nueva fecha calendario respecto a la barra previa)
    day_change = df.index.to_series().dt.date
    is_first_bar_of_day = day_change.ne(day_change.shift(1))
    is_first_bar_of_day.iloc[0] = True

    # retorno acumulado de las ultimas lookback_w barras (cerradas, sin la actual)
    close_lag = df["close"].shift(1)
    close_lag_w = df["close"].shift(1 + lookback_w)
    cum_ret_w = close_lag - close_lag_w

    ext_threshold = ext_mult * atr20
    not_overextended = cum_ret_w <= ext_threshold

    trigger = is_target_dow & is_first_bar_of_day & not_overextended

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["dow"] = dow.astype(float)
    out["is_target_dow"] = is_target_dow.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["cum_ret_w"] = cum_ret_w
    out["ext_threshold"] = ext_threshold
    out["not_overextended"] = not_overextended.astype(float)
    out["trigger"] = trigger.astype(float)
    return out


def generate_signals(df, target_dow, hold_bars, lookback_w, ext_mult, stop_mult):
    ind = indicators(df, target_dow, hold_bars, lookback_w, ext_mult, stop_mult)
    n = len(df)

    entries = ind["trigger"].fillna(0).astype(bool)

    atr20 = ind["atr20"]
    close = df["close"]

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = atr20.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_price - stop_mult * entry_atr

        time_exit_idx = min(i + hold_bars, n - 1)
        exit_idx = time_exit_idx

        # buscar si el stop se toca antes del limite temporal
        for j in range(i + 1, time_exit_idx + 1):
            if low_arr[j] <= stop_level:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    return entries, exits