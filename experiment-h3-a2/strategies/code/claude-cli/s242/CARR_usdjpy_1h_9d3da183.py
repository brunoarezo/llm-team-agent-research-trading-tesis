import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "vol_mult": (0.3, 2.0, "float"),
    "hold_bars": (1, 8, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, atr_n, vol_mult, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    realized_range = (
        high.rolling(window=atr_n, min_periods=atr_n).max()
        - low.rolling(window=atr_n, min_periods=atr_n).min()
    )
    realized_range_avg60 = realized_range.rolling(window=60, min_periods=60).mean()
    calm_ratio = realized_range / realized_range_avg60

    is_entry_hour = pd.Series(
        (df.index.hour == hora_entrada).astype(float), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["realized_range"] = realized_range
    out["realized_range_avg60"] = realized_range_avg60
    out["calm_ratio"] = calm_ratio
    out["is_entry_hour"] = is_entry_hour
    return out


def generate_signals(df, hora_entrada, atr_n, vol_mult, hold_bars, stop_mult):
    ind = indicators(df, hora_entrada, atr_n, vol_mult, hold_bars, stop_mult)

    # Todo se evalúa con la barra previa ya cerrada: sin mirar el rango de la barra actual.
    calm_prev = (ind["calm_ratio"] < vol_mult).shift(1).fillna(False).to_numpy()
    is_entry_hour = ind["is_entry_hour"].astype(bool).to_numpy()
    atr_prev = ind["atr"].shift(1).to_numpy()

    close = df["close"].to_numpy()
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_mult * entry_atr
            if bars_held >= hold_bars or close[i] <= stop_level:
                exits.iloc[i] = True
                in_position = False
        else:
            if is_entry_hour[i] and calm_prev[i] and not np.isnan(atr_prev[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr_prev[i]

    return entries, exits