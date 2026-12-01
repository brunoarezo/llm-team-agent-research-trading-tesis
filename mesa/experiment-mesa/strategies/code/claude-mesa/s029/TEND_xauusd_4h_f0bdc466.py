import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (8, 30, "int"),
    "q": (8, 30, "int"),
    "p_frac": (0.4, 0.85, "float"),
    "hold": (4, 20, "int"),
    "atr_mult": (1.5, 3.5, "float"),
}


def indicators(df, n, q, p_frac, hold, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n = int(n)
    q = int(q)
    hold = int(hold)

    # Rolling max of closes over window of n bars ending at t (disparador)
    rolling_max_close = close.rolling(window=n, min_periods=n).max()
    is_new_high = close >= rolling_max_close

    # SMA50 of closes, used for persistence filter
    sma50 = close.rolling(window=50, min_periods=50).mean()
    above_sma = (close > sma50).astype(float)

    # Persistence window: q bars ending n bars before t -> shift by n, then rolling mean over q
    shifted_above = above_sma.shift(n)
    persistence_frac = shifted_above.rolling(window=q, min_periods=q).mean()

    passes_persistence = persistence_frac >= p_frac

    # ATR(14)
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    # broker hour, if index has datetime info
    try:
        broker_hour = df.index.hour
        broker_hour = pd.Series(broker_hour, index=df.index)
    except Exception:
        broker_hour = pd.Series(np.nan, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rolling_max_close"] = rolling_max_close
    out["is_new_high"] = is_new_high.astype(float)
    out["sma50"] = sma50
    out["persistence_frac"] = persistence_frac
    out["passes_persistence"] = passes_persistence.astype(float)
    out["atr14"] = atr14
    out["broker_hour"] = broker_hour
    return out


def generate_signals(df, n, q, p_frac, hold, atr_mult):
    n = int(n)
    q = int(q)
    hold = int(hold)
    hard_cap = 30

    ind = indicators(df, n, q, p_frac, hold, atr_mult)
    close = df["close"]

    not_midnight = ind["broker_hour"] != 0
    not_midnight = not_midnight.fillna(True)

    entry_condition = (
        (ind["is_new_high"] > 0.5)
        & (ind["passes_persistence"] > 0.5)
        & not_midnight
    )
    entry_condition = entry_condition.fillna(False)

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    entry_cond_arr = entry_condition.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()
    broker_hour_arr = ind["broker_hour"].to_numpy()

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_atr = np.nan

    i = 0
    while i < n_bars:
        if not in_position:
            if entry_cond_arr[i]:
                in_position = True
                entry_idx = i
                entry_close = close_arr[i]
                entry_atr = atr_arr[i]
                entries[i] = True
        else:
            bars_held = i - entry_idx
            stop_triggered = False
            if not np.isnan(entry_atr):
                stop_level = entry_close - atr_mult * entry_atr
                if close_arr[i] <= stop_level:
                    stop_triggered = True

            hold_triggered = bars_held >= hold
            cap_triggered = bars_held >= hard_cap

            should_exit = stop_triggered or hold_triggered or cap_triggered

            if should_exit:
                # Midnight bar rule: don't execute exit at broker hour == 0
                hb = broker_hour_arr[i]
                if not (np.isnan(hb) if isinstance(hb, float) else False) and hb == 0:
                    # postpone: do not exit here, wait for next operable bar
                    pass
                else:
                    exits[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_close = np.nan
                    entry_atr = np.nan
        i += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s