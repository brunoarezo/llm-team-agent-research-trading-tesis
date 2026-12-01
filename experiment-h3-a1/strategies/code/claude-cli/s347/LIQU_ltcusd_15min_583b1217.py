import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (7, 28, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "vol_len": (10, 40, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, atr_len, drop_atr, vol_len, vol_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    drop_size = open_ - close
    drop_norm = drop_size / atr.replace(0, np.nan)

    vol_sma = volume.rolling(vol_len, min_periods=vol_len).mean()

    bearish_bar = (close < open_) & (drop_size > drop_atr * atr)
    prev_volume = volume.shift(1)
    activity_peak = prev_volume > vol_mult * vol_sma.shift(1)
    activity_exhaustion = volume < prev_volume

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["drop_size"] = drop_size
    out["drop_norm"] = drop_norm
    out["vol_sma"] = vol_sma
    out["prev_volume"] = prev_volume
    out["bearish_bar"] = bearish_bar.astype(float)
    out["activity_peak"] = activity_peak.astype(float)
    out["activity_exhaustion"] = activity_exhaustion.astype(float)
    return out


def generate_signals(df, atr_len, drop_atr, vol_len, vol_mult, hold_max):
    ind = indicators(df, atr_len, drop_atr, vol_len, vol_mult, hold_max)

    bearish_bar = ind["bearish_bar"].fillna(0).astype(bool)
    activity_peak = ind["activity_peak"].fillna(0).astype(bool)
    activity_exhaustion = ind["activity_exhaustion"].fillna(0).astype(bool)

    capitulation_bar = bearish_bar & activity_peak & activity_exhaustion

    entries = capitulation_bar.shift(1)
    entries = entries.fillna(False).astype(bool)

    drop_bar_open = df["open"].where(capitulation_bar).shift(1).ffill()

    recovery = (df["close"] > drop_bar_open).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = df["close"].to_numpy()
    open_vals = df["open"].to_numpy()
    drop_open_vals = drop_bar_open.to_numpy()

    for idx in entry_idx:
        ref_open = drop_open_vals[idx]
        exit_pos = None
        limit = min(idx + hold_max, n - 1)
        for j in range(idx, limit + 1):
            if not np.isnan(ref_open) and close_vals[j] > ref_open:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exits.iloc[exit_pos] = True

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits