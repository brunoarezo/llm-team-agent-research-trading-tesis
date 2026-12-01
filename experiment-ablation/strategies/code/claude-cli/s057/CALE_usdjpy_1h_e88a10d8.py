import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (8, 18, "int"),
    "lookback_n": (2, 12, "int"),
    "range_mult_k": (1.0, 3.0, "float"),
    "median_window_m": (5, 60, "int"),
    "hold_h": (1, 8, "int"),
}


def _compute_features(df, lookback_n, range_mult_k, median_window_m):
    close = df["close"]

    # Continuidad: cierre previo vs cierre de N horas antes (solo datos pasados)
    prev_close = close.shift(1)
    close_n_before = close.shift(1 + lookback_n)
    continuity_diff = prev_close - close_n_before
    continuity_ok = (continuity_diff > 0).fillna(False)

    # Rango realizado del día calendario previo (completo, sin datos futuros)
    dates = df.index.normalize()
    daily = df[["high", "low"]].resample("D").agg({"high": "max", "low": "min"})
    daily_range = daily["high"] - daily["low"]
    prev_day_range = daily_range.shift(1)
    median_range = prev_day_range.rolling(
        median_window_m, min_periods=3
    ).median()

    prev_day_range_h = pd.Series(
        prev_day_range.reindex(dates).values, index=df.index
    )
    median_range_h = pd.Series(
        median_range.reindex(dates).values, index=df.index
    )

    range_ratio = prev_day_range_h / median_range_h
    range_ok = (prev_day_range_h <= range_mult_k * median_range_h).fillna(False)

    stop_ref_low = df["low"].shift(1)

    return {
        "prev_close": prev_close,
        "close_n_before": close_n_before,
        "continuity_diff": continuity_diff,
        "continuity_ok": continuity_ok,
        "prev_day_range": prev_day_range_h,
        "median_range": median_range_h,
        "range_ratio": range_ratio,
        "range_ok": range_ok,
        "stop_ref_low": stop_ref_low,
    }


def indicators(df, entry_hour, lookback_n, range_mult_k, median_window_m, hold_h):
    feats = _compute_features(df, lookback_n, range_mult_k, median_window_m)
    out = pd.DataFrame(index=df.index)
    out["hour"] = df.index.hour
    out["prev_close"] = feats["prev_close"]
    out["close_n_before"] = feats["close_n_before"]
    out["continuity_diff"] = feats["continuity_diff"]
    out["prev_day_range"] = feats["prev_day_range"]
    out["median_range"] = feats["median_range"]
    out["range_ratio"] = feats["range_ratio"]
    out["stop_ref_low"] = feats["stop_ref_low"]
    return out


def generate_signals(df, entry_hour, lookback_n, range_mult_k, median_window_m, hold_h):
    feats = _compute_features(df, lookback_n, range_mult_k, median_window_m)

    hour_ok = pd.Series(df.index.hour == entry_hour, index=df.index)
    entries = (hour_ok & feats["continuity_ok"] & feats["range_ok"]).fillna(False)

    n = len(df)
    low_vals = df["low"].values
    close_vals = df["close"].values
    exits = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries.values)[0]
    for pos in entry_positions:
        stop_ref = low_vals[pos - 1] if pos > 0 else np.nan
        end_pos = min(pos + hold_h, n - 1)
        exited = False
        for j in range(pos + 1, end_pos + 1):
            if not np.isnan(stop_ref) and close_vals[j] < stop_ref:
                exits[j] = True
                exited = True
                break
        if not exited:
            exits[end_pos] = True

    exits = pd.Series(exits, index=df.index)
    return entries, exits