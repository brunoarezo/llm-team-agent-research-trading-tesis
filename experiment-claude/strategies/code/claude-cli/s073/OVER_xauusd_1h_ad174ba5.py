import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 22, "int"),
    "atr_n": (7, 30, "int"),
    "vol_pct": (20.0, 60.0, "float"),
    "hold_bars": (6, 14, "int"),
}


def indicators(df, hora_cierre, atr_n, vol_pct, hold_bars):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n).mean()

    atr_percentile = atr.rolling(250, min_periods=atr_n).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["hora"] = df.index.hour
    return out


def generate_signals(df, hora_cierre, atr_n, vol_pct, hold_bars):
    ind = indicators(df, hora_cierre, atr_n, vol_pct, hold_bars)

    is_close_hour = ind["hora"] == hora_cierre
    low_vol = ind["atr_percentile"] < vol_pct

    entries = (is_close_hour & low_vol).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exit_arr[exit_positions[valid]] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits