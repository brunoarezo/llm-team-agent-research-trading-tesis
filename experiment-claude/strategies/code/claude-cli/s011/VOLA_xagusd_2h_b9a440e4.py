import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_period": (10, 40, "int"),
    "lookback_percentile": (100, 400, "int"),
    "compression_decile": (0.05, 0.30, "float"),
    "time_limit_bars": (6, 24, "int"),
    "atr_fail_mult": (0.2, 1.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, range_period, lookback_percentile, compression_decile, time_limit_bars, atr_fail_mult):
    tr = _true_range(df)
    atr_range = tr.rolling(range_period).mean()
    atr20 = tr.rolling(20).mean()

    # percentil histórico del ATR de rango dentro de la ventana de lookback (solo pasado)
    def _rank_last(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) < 2:
            return np.nan
        return (valid < valid[-1]).sum() / (len(valid) - 1)

    rank = atr_range.rolling(lookback_percentile, min_periods=max(20, range_period)).apply(
        _rank_last, raw=True
    )
    is_compressed = rank <= compression_decile

    r_low = df["low"].rolling(range_period).min()
    r_high = df["high"].rolling(range_period).max()

    out = pd.DataFrame(index=df.index)
    out["atr_range"] = atr_range
    out["atr20"] = atr20
    out["compression_rank"] = rank
    out["is_compressed"] = is_compressed
    out["r_low"] = r_low
    out["r_high"] = r_high
    return out


def generate_signals(df, range_period, lookback_percentile, compression_decile, time_limit_bars, atr_fail_mult):
    ind = indicators(df, range_period, lookback_percentile, compression_decile, time_limit_bars, atr_fail_mult)

    compressed_prev = ind["is_compressed"].shift(1).fillna(False).astype(bool)
    r_low_prev = ind["r_low"].shift(1)
    r_high_prev = ind["r_high"].shift(1)

    broke_low = df["low"] < r_low_prev
    closed_back_inside = df["close"] > r_low_prev

    entries = compressed_prev & broke_low & closed_back_inside
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.to_numpy())[0]
    close_vals = df["close"].to_numpy()
    atr20_vals = ind["atr20"].to_numpy()
    r_low_at_entry_vals = r_low_prev.to_numpy()
    r_high_at_entry_vals = r_high_prev.to_numpy()

    for i in entry_idx:
        target = r_high_at_entry_vals[i]
        invalid_level = r_low_at_entry_vals[i] - atr_fail_mult * atr20_vals[i]
        deadline = min(i + time_limit_bars, n - 1)
        exit_i = None
        for j in range(i + 1, deadline + 1):
            c = close_vals[j]
            if np.isnan(c):
                continue
            if not np.isnan(target) and c >= target:
                exit_i = j
                break
            if not np.isnan(invalid_level) and c < invalid_level:
                exit_i = j
                break
        if exit_i is None:
            exit_i = deadline
        if exit_i < n:
            exits.iloc[exit_i] = True

    return entries, exits