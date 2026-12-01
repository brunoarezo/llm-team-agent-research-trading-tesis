import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "vol_mult": (1.3, 3.5, "float"),
    "cuerpo_max": (0.2, 0.6, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, vol_n, atr_n, vol_mult, cuerpo_max, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean()
    v = volume / vol_avg

    rng = (high - low) / atr

    body_frac = (close - open_).abs() / (high - low)

    net_down = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "v": v,
            "rng": rng,
            "body_frac": body_frac,
            "atr": atr,
            "vol_avg": vol_avg,
            "net_down": net_down,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, atr_n, vol_mult, cuerpo_max, hold_bars):
    ind = indicators(df, vol_n, atr_n, vol_mult, cuerpo_max, hold_bars)

    v = ind["v"]
    rng = ind["rng"]
    body_frac = ind["body_frac"]
    close = df["close"]
    open_ = df["open"]

    valid = v.notna() & rng.notna() & body_frac.notna()

    entries = (
        valid
        & (v > vol_mult)
        & (rng > 1)
        & (body_frac < cuerpo_max)
        & (close < open_)
    )
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_mask = np.zeros(n, dtype=bool)

    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exit_mask[exit_positions] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits