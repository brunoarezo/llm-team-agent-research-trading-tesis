import pandas as pd

PARAM_SPACE = {
    "n_corto": (5, 30, "int"),
    "n_largo": (20, 120, "int"),
    "ratio_in": (0.3, 0.9, "float"),
    "ratio_out": (0.8, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_corto, n_largo, ratio_in, ratio_out, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    rv_c = tr.rolling(n_corto, min_periods=n_corto).mean()
    rv_l = tr.rolling(n_largo, min_periods=n_largo).mean()
    vol_ratio = rv_c / rv_l
    ma_largo = close.rolling(n_largo, min_periods=n_largo).mean()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["rv_c"] = rv_c
    out["rv_l"] = rv_l
    out["vol_ratio"] = vol_ratio
    out["ma_largo"] = ma_largo
    return out


def generate_signals(df, n_corto, n_largo, ratio_in, ratio_out, hold_max):
    ind = indicators(df, n_corto, n_largo, ratio_in, ratio_out, hold_max)
    vol_ratio = ind["vol_ratio"]
    ma_largo = ind["ma_largo"]
    close = df["close"]

    compression = (vol_ratio < ratio_in).fillna(False)
    trend_up = (close > ma_largo).fillna(False)
    entry_cond = compression & trend_up
    expansion = (vol_ratio > ratio_out).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    for i in range(len(df)):
        if not in_position:
            if entry_cond.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if expansion.iloc[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits