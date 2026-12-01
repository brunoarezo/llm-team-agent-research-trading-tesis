import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_rapida": (10, 90, "int"),
    "ema_lenta": (100, 260, "int"),
    "mom_bars": (10, 90, "int"),
    "atr_mult": (1.0, 5.0, "float"),
}


def indicators(df, ema_rapida, ema_lenta, mom_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ema_fast = close.ewm(span=ema_rapida, adjust=False).mean()
    ema_slow = close.ewm(span=ema_lenta, adjust=False).mean()

    mom_short = close.pct_change(mom_bars)
    mom_long = close.pct_change(mom_bars * 4)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["ema_fast"] = ema_fast
    out["ema_slow"] = ema_slow
    out["mom_short"] = mom_short
    out["mom_long"] = mom_long
    out["atr"] = atr
    out["atr_mult_val"] = atr_mult
    return out


def generate_signals(df, ema_rapida, ema_lenta, mom_bars, atr_mult):
    close = df["close"]
    ind = indicators(df, ema_rapida, ema_lenta, mom_bars, atr_mult)

    ema_fast = ind["ema_fast"]
    ema_slow = ind["ema_slow"]
    mom_short = ind["mom_short"]
    mom_long = ind["mom_long"]
    atr = ind["atr"]

    trend_up = (close > ema_fast) & (ema_fast > ema_slow)
    mom_ok = (mom_short > 0) & (mom_long > 0)

    entries_raw = (trend_up & mom_ok).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ema_fast_vals = ema_fast.values
    atr_vals = atr.values
    mom_short_vals = mom_short.values
    entries_raw_vals = entries_raw.values

    in_position = False
    peak_close = -np.inf

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                peak_close = close_vals[i]
                entries.iloc[i] = True
        else:
            peak_close = max(peak_close, close_vals[i])

            cond_a = close_vals[i] < ema_fast_vals[i] if not np.isnan(ema_fast_vals[i]) else False
            cond_b = False
            if not np.isnan(atr_vals[i]):
                cond_b = (peak_close - close_vals[i]) > atr_mult * atr_vals[i]
            cond_c = mom_short_vals[i] < 0 if not np.isnan(mom_short_vals[i]) else False

            if cond_a or cond_b or cond_c:
                exits.iloc[i] = True
                in_position = False
                peak_close = -np.inf

    return entries, exits