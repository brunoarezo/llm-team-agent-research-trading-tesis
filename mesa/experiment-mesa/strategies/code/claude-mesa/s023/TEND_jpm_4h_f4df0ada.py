import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (4, 20, "int"),
    "p": (1, 5, "int"),
    "hold": (3, 10, "int"),
}

def indicators(df, m, p, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr20_abs = tr.rolling(20, min_periods=20).mean()
    atr20_pct = atr20_abs / close * 100.0

    # Techo H: maximo de high sobre m barras que terminan p barras antes de t,
    # es decir barras t-m-p .. t-p-1
    H_raw = high.rolling(m, min_periods=m).max()
    H = H_raw.shift(p)

    # ATR20 debe estar medido en t-p (previas a t-p)
    atr20_shift = atr20_pct.shift(p)

    band = 1.5 * atr20_shift * math.sqrt(p)
    threshold = H - band

    # Repisa: p barras t-p .. t-1
    repisa_max_high = high.rolling(p, min_periods=p).max().shift(1)
    repisa_min_low = low.rolling(p, min_periods=p).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["H"] = H
    out["atr20_pct"] = atr20_pct
    out["threshold"] = threshold
    out["repisa_max_high"] = repisa_max_high
    out["repisa_min_low"] = repisa_min_low
    out["close"] = close
    out["open"] = open_
    return out


def generate_signals(df, m, p, hold):
    ind = indicators(df, m, p, hold)

    H = ind["H"]
    threshold = ind["threshold"]
    repisa_max_high = ind["repisa_max_high"]
    repisa_min_low = ind["repisa_min_low"]
    close = df["close"]
    open_ = df["open"]

    not_midnight = df.index.hour != 0

    cond1 = repisa_max_high < H
    cond2 = repisa_min_low > threshold
    cond3 = (close > H) & (close > open_)
    cond4 = pd.Series(not_midnight, index=df.index)

    raw_entry = cond1 & cond2 & cond3 & cond4
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_threshold = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i] and not_midnight[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_threshold = threshold.iloc[i]
        else:
            bars_held = i - entry_idx

            exit_time = bars_held >= hold
            exit_invalid = (not np.isnan(entry_threshold)) and (close.iloc[i] < entry_threshold)
            exit_hard = bars_held >= 12

            should_exit = exit_time or exit_invalid or exit_hard

            if should_exit:
                if not_midnight[i]:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_threshold = np.nan
                # si es barra 00:00, se posterga al siguiente cierre operable
                # (simplemente no se marca salida esta barra, se reintenta
                # la proxima iteracion ya que should_exit seguira cumpliendose)

    return entries, exits