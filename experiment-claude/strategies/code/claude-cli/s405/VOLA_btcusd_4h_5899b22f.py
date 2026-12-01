import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_bars": (4, 36, "int"),
    "lookback_bars": (40, 240, "int"),
    "percentil_compresion": (0.10, 0.45, "float"),
    "donchian_bars": (8, 48, "int"),
    "hold_max": (8, 72, "int"),
}


def indicators(df, atr_bars, lookback_bars, percentil_compresion, donchian_bars, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_bars, min_periods=atr_bars).mean()

    # percentil del ATR actual dentro de su distribucion de las lookback_bars
    # barras previas (sin incluir la actual), usando solo datos pasados.
    def rank_pct(arr):
        current = arr[-1]
        past = arr[:-1]
        if np.isnan(current) or len(past) == 0:
            return np.nan
        valid = past[~np.isnan(past)]
        if len(valid) == 0:
            return np.nan
        return (valid < current).sum() / len(valid)

    atr_percentile = atr.rolling(lookback_bars + 1, min_periods=lookback_bars + 1).apply(
        rank_pct, raw=True
    )

    compression = atr_percentile < percentil_compresion

    donchian_high = high.shift(1).rolling(donchian_bars, min_periods=donchian_bars).max()
    donchian_low = low.shift(1).rolling(donchian_bars, min_periods=donchian_bars).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["compression"] = compression
    out["donchian_high"] = donchian_high
    out["donchian_low"] = donchian_low
    return out


def generate_signals(df, atr_bars, lookback_bars, percentil_compresion, donchian_bars, hold_max):
    ind = indicators(df, atr_bars, lookback_bars, percentil_compresion, donchian_bars, hold_max)
    close = df["close"]

    compression_prev = ind["compression"].shift(1).fillna(False).astype(bool)
    breakout_up = close > ind["donchian_high"]
    breakout_down = close < ind["donchian_low"]

    entries_raw = (compression_prev & breakout_up).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entry_idx = -1

    entries_arr = entries_raw.to_numpy()
    breakdown_arr = breakout_down.fillna(False).to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            structural_exit = bool(breakdown_arr[i])
            time_exit = bars_held >= hold_max
            if structural_exit or time_exit:
                exits_out[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits