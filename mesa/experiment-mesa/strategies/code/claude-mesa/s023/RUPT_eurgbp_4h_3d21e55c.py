import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_high": (15, 45, "int"),
    "b_atr": (0.2, 0.8, "float"),
    "hold": (6, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, k_high, b_atr, hold):
    close = df["close"]
    high = df["high"]

    tr = _true_range(df)
    atr20_abs = tr.rolling(window=20, min_periods=20).mean()
    atr20_pct = (atr20_abs / close) * 100.0

    # level: max high de las k_high barras anteriores a t, sin incluir la actual
    level = high.shift(1).rolling(window=k_high, min_periods=k_high).max()

    threshold_long = level + b_atr * atr20_pct / 100.0 * close
    threshold_stop = level - b_atr * atr20_pct / 100.0 * close

    # primer asalto: nivel no superado en las 3 barras anteriores (close < level previo en esas barras)
    broke_prev = close > level
    broke_recent_sum = broke_prev.shift(1).rolling(window=3, min_periods=3).sum()

    out = pd.DataFrame(index=df.index)
    out["atr20_pct"] = atr20_pct
    out["level"] = level
    out["threshold_long"] = threshold_long
    out["threshold_stop"] = threshold_stop
    out["broke_recent_sum"] = broke_recent_sum
    out["hour"] = df.index.hour if hasattr(df.index, "hour") else np.nan
    return out


def generate_signals(df, k_high, b_atr, hold):
    close = df["close"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, k_high, b_atr, hold)
    level = ind["level"]
    threshold_long = ind["threshold_long"]
    threshold_stop = ind["threshold_stop"]
    broke_recent_sum = ind["broke_recent_sum"]

    allowed_hours = {8, 12, 16}
    try:
        hours = df.index.hour
    except AttributeError:
        hours = pd.Series(np.nan, index=df.index)
    hour_ok = pd.Series(hours, index=df.index).isin(allowed_hours)

    cond_level_ok = level.notna()
    cond_breakout = close >= threshold_long
    cond_first_assault = broke_recent_sum.fillna(0) == 0

    raw_entry = (hour_ok & cond_level_ok & cond_breakout & cond_first_assault).fillna(False)

    close_vals = close.to_numpy()
    threshold_stop_vals = threshold_stop.to_numpy()
    hours_vals = pd.Series(hours, index=df.index).to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    hard_stop_bars = 24  # 4 jornadas de broker, estrictamente > hold maximo declarado (12)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
            continue

        # ya hay posicion abierta: evaluar condiciones de salida
        bars_since_entry = i - entry_idx

        exit_by_time = bars_since_entry >= hold
        exit_by_invalidation = (
            not np.isnan(threshold_stop_vals[i]) and close_vals[i] < threshold_stop_vals[i]
        )
        exit_by_hard_stop = bars_since_entry >= hard_stop_bars

        should_exit = exit_by_time or exit_by_invalidation or exit_by_hard_stop

        if should_exit:
            exit_hour = hours_vals[i]
            if exit_hour == 0:
                # posponer la salida a la barra de las 04:00 (siguiente barra operable)
                continue
            exits[i] = True
            in_position = False
            entry_idx = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s