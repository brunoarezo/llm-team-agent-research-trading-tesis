import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_bars": (6, 40, "int"),
    "ema_len": (30, 220, "int"),
    "hold_bars": (3, 20, "int"),
    "vol_floor": (5, 35, "float"),
    "stop_frac": (0.0015, 0.0090, "float"),
}


def indicators(df, mom_bars, ema_len, hold_bars, vol_floor, stop_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema = close.ewm(span=ema_len, adjust=False).mean()
    ema_prev = ema.shift(mom_bars)
    close_prev = close.shift(mom_bars)

    mom = close - close_prev
    ema_rising = ema - ema_prev

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    vol_bps = (atr / close) * 10000.0

    stop_level = ema * (1.0 - stop_frac)

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["ema_rising"] = ema_rising
    out["mom"] = mom
    out["atr"] = atr
    out["vol_bps"] = vol_bps
    out["stop_level"] = stop_level
    return out


def generate_signals(df, mom_bars, ema_len, hold_bars, vol_floor, stop_frac):
    close = df["close"]
    ind = indicators(df, mom_bars, ema_len, hold_bars, vol_floor, stop_frac)

    ema = ind["ema"]
    ema_rising = ind["ema_rising"]
    mom = ind["mom"]
    vol_bps = ind["vol_bps"]
    stop_level = ind["stop_level"]

    cond_mom = mom > 0
    cond_trend = (close > ema) & (ema_rising > 0)
    cond_vol = vol_bps >= vol_floor

    raw_entry = cond_mom & cond_trend & cond_vol
    raw_entry = raw_entry.fillna(False)

    stop_hit_raw = (close < stop_level).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    entry_vals = raw_entry.to_numpy()
    stop_vals = stop_hit_raw.to_numpy()

    for i in range(n):
        if in_position:
            bars_held += 1
            if stop_vals[i] or bars_held >= hold_bars:
                exits[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits