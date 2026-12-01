import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (60, 250, "int"),
    "slope_bars": (5, 50, "int"),
    "pull_bars": (4, 25, "int"),
    "max_hold_bars": (8, 40, "int"),
}


def indicators(df, trend_len, slope_bars, pull_bars, max_hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_prev = sma_trend.shift(slope_bars)
    slope_up = sma_trend - sma_trend_prev

    regime_up = (close > sma_trend) & (slope_up > 0)

    rolling_low_close = close.rolling(pull_bars).min()
    is_pullback_low = close <= rolling_low_close

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range
    close_pos_in_range = close_pos_in_range.fillna(0.0)

    rolling_high_pull = high.rolling(pull_bars).max()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev"] = sma_trend_prev
    out["slope_up"] = slope_up
    out["regime_up"] = regime_up.astype(float)
    out["rolling_low_close"] = rolling_low_close
    out["is_pullback_low"] = is_pullback_low.astype(float)
    out["close_pos_in_range"] = close_pos_in_range
    out["rolling_high_pull"] = rolling_high_pull
    return out


def generate_signals(df, trend_len, slope_bars, pull_bars, max_hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_prev = sma_trend.shift(slope_bars)
    slope_up = sma_trend - sma_trend_prev

    regime_up = (close > sma_trend) & (slope_up > 0)

    rolling_low_close = close.rolling(pull_bars).min()
    is_pullback_low = close <= rolling_low_close

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = ((close - low) / bar_range).fillna(0.0)
    absorption = close_pos_in_range > 0.5

    valid = sma_trend.notna() & sma_trend_prev.notna() & rolling_low_close.notna()

    entries = regime_up & is_pullback_low & absorption & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()
    high_vals = high.to_numpy()

    for idx in entry_idx:
        # umbral de ruptura del retroceso: máximo de las pull_bars barras previas a la entrada
        start = max(0, idx - pull_bars)
        if start >= idx:
            continue
        pullback_high = np.nanmax(high_vals[start:idx])

        last_bar = min(idx + max_hold_bars, n - 1)
        exit_pos = None
        for j in range(idx + 1, last_bar + 1):
            broke_regime = (not np.isnan(sma_vals[j])) and (close_vals[j] < sma_vals[j])
            resolved_up = close_vals[j] > pullback_high
            if resolved_up or broke_regime:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = last_bar
        exits.iloc[exit_pos] = True

    return entries, exits