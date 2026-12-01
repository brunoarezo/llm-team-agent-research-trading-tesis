import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (3, 15, "int"),
    "a": (0.2, 1.2, "float"),
    "hold_mult": (2, 8, "int"),
}


def _atr(df, length):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=length, min_periods=length).mean()
    return atr


def indicators(df, k, a, hold_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr14 = _atr(df, 14)
    # ATR computed only with bars closed up to t-k inclusive
    A = atr14.shift(k)

    # techo cerrado: max(high[t-1-k] .. high[t-2]), window of length k, ending at t-2
    L1 = high.shift(2).rolling(window=k, min_periods=k).max()

    threshold = L1 + a * A * math.sqrt(2.0)

    cond = (close.shift(1) > L1) & (close > close.shift(1)) & (close >= threshold)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["A_lagged"] = A
    out["L1_techo"] = L1
    out["threshold"] = threshold
    out["cond"] = cond.astype(float)
    return out


def generate_signals(df, k, a, hold_mult):
    ind = indicators(df, k, a, hold_mult)
    cond = ind["cond"].fillna(0).astype(bool)

    cond_prev = cond.shift(1).fillna(False)

    # medianoche guard: broker hour 00:00 -> discard signal, not carried forward
    try:
        hours = df.index.hour
    except AttributeError:
        hours = pd.Series(0, index=df.index)
    is_midnight = pd.Series(hours == 0, index=df.index)

    raw_entry = cond & (~cond_prev)
    entry_signal = raw_entry & (~is_midnight)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    atr_vals = ind["atr14"].values
    entry_sig_vals = entry_signal.values
    midnight_vals = is_midnight.values

    hold_bars = int(round(hold_mult * k))
    if hold_bars < 1:
        hold_bars = 1

    in_position = False
    entry_idx = -1
    P0 = np.nan
    A0 = np.nan

    i = 0
    while i < n:
        if not in_position:
            if entry_sig_vals[i] and not math.isnan(atr_vals[i]) if not np.isnan(close[i]) else False:
                pass
            if entry_sig_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                P0 = close[i]
                A0 = atr_vals[i]
        else:
            t_minus_e = i - entry_idx
            stop_hit = low[i] <= (P0 - 2.5 * A0)
            time_hit = t_minus_e >= hold_bars
            if stop_hit or time_hit:
                if midnight_vals[i]:
                    # defer exit to next operable bar's close
                    j = i + 1
                    while j < n and midnight_vals[j]:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                        in_position = False
                        entry_idx = -1
                    else:
                        # no further operable bar; force exit at last bar available
                        exits.iloc[i] = True
                        in_position = False
                        entry_idx = -1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
        i += 1

    return entries, exits