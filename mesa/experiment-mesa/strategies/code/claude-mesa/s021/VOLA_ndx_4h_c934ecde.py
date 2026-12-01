import pandas as pd
import numpy as np

PARAM_SPACE = {
    "e": (1.1, 1.85, "float"),
    "hold": (4, 9, "int"),
    "stop_atr": (1.5, 2.5, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, e, hold, stop_atr):
    atr = _atr(df, 14)
    rng = df["high"] - df["low"]
    atr_prev = atr.shift(1)
    broker_hour = df.index.hour
    hour_ok = pd.Series(broker_hour, index=df.index).isin([12, 16, 20])

    rng_ratio = rng / atr_prev
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    cond = (
        hour_ok
        & (rng >= e * atr_prev)
        & (df["close"] >= df["low"] + 0.75 * rng)
    )
    cond = cond.fillna(False)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["range"] = rng
    out["rng_ratio"] = rng_ratio
    out["close_pos"] = close_pos
    out["hour_ok"] = hour_ok
    out["cond"] = cond
    return out


def generate_signals(df, e, hold, stop_atr):
    ind = indicators(df, e, hold, stop_atr)
    cond = ind["cond"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_vals = cond.values
    cond_prev_false = ~cond_vals[:-1] if n > 1 else np.array([], dtype=bool)
    cross = np.zeros(n, dtype=bool)
    if n > 1:
        cross[1:] = cond_prev_false & cond_vals[1:]

    closes = df["close"].values
    atr_vals = atr.values
    broker_hour = df.index.hour.values

    in_position = False
    entry_idx = -1
    p0 = np.nan
    a0 = np.nan
    deferred_entry = False

    i = 0
    while i < n:
        if not in_position:
            if deferred_entry:
                # confirm entry at this bar's close (deferred from midnight guard)
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                p0 = closes[i]
                a0 = atr_vals[i] if not np.isnan(atr_vals[i]) else np.nan
                deferred_entry = False
                i += 1
                continue

            if cross[i]:
                if broker_hour[i] == 0:
                    # midnight guard: defer entry to next bar's close
                    deferred_entry = True
                elif not np.isnan(atr_vals[i]):
                    entries.iloc[i] = True
                    in_position = True
                    entry_idx = i
                    p0 = closes[i]
                    a0 = atr_vals[i]
            i += 1
        else:
            bars_held = i - entry_idx
            stop_hit = (not np.isnan(a0)) and (closes[i] <= p0 - stop_atr * a0)
            time_hit = bars_held >= hold

            if stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                p0 = np.nan
                a0 = np.nan
            i += 1

    if in_position and n > 0:
        exits.iloc[-1] = True

    return entries, exits