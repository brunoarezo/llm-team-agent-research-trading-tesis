import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_short": (5, 30, "int"),
    "n_long": (60, 200, "int"),
    "compression_pct": (0.1, 0.5, "float"),
    "ma_period": (50, 200, "int"),
    "atr_stop_mult": (1.0, 4.0, "float"),
}

_PCTILE_WINDOW = 1560   # ventana ~6 meses en barras de 2h para el percentil del ratio de ATR
_MAX_HOLD_BARS = 40     # tiempo máximo de tenencia (~7 sesiones de 2h)


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _rolling_percentile(series, window):
    min_p = max(5, window // 4)

    def _rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        return (x <= x[-1]).sum() / len(x)

    return series.rolling(window, min_periods=min_p).apply(_rank_last, raw=True)


def indicators(df, n_short, n_long, compression_pct, ma_period, atr_stop_mult):
    atr_short = _atr(df, n_short)
    atr_long = _atr(df, n_long)
    atr_ratio = atr_short / atr_long

    ratio_pctile = _rolling_percentile(atr_ratio, _PCTILE_WINDOW)
    compression = (ratio_pctile < compression_pct).astype(float)

    breakout_level = df["high"].rolling(n_short, min_periods=n_short).max().shift(1)
    ma = df["close"].rolling(ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_short"] = atr_short
    out["atr_long"] = atr_long
    out["atr_ratio"] = atr_ratio
    out["atr_ratio_pctile"] = ratio_pctile
    out["compression"] = compression
    out["breakout_level"] = breakout_level
    out["ma"] = ma
    return out


def generate_signals(df, n_short, n_long, compression_pct, ma_period, atr_stop_mult):
    ind = indicators(df, n_short, n_long, compression_pct, ma_period, atr_stop_mult)

    compression_prev = ind["compression"].shift(1) > 0.5
    trend_ok = df["close"] > ind["ma"]
    breakout_ok = df["close"] > ind["breakout_level"]

    raw_entry = (breakout_ok & compression_prev & trend_ok).fillna(False)

    close = df["close"].values
    high = df["high"].values
    atr_short = ind["atr_short"].values
    breakout_level = ind["breakout_level"].values
    raw_entry_vals = raw_entry.values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_max_high = -np.inf
    entry_breakout_level = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and not math.isnan(atr_short[i]) and not math.isnan(breakout_level[i]):
                entries[i] = True
                in_position = True
                running_max_high = high[i]
                entry_breakout_level = breakout_level[i]
                bars_held = 0
            continue

        bars_held += 1
        if high[i] > running_max_high:
            running_max_high = high[i]

        if not math.isnan(atr_short[i]):
            trailing_stop = running_max_high - atr_stop_mult * atr_short[i]
        else:
            trailing_stop = -np.inf

        exit_now = False
        if close[i] < trailing_stop:
            exit_now = True
        elif close[i] < entry_breakout_level:
            exit_now = True
        elif bars_held >= _MAX_HOLD_BARS:
            exit_now = True

        if exit_now:
            exits[i] = True
            in_position = False
            running_max_high = -np.inf
            entry_breakout_level = np.nan
            bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s