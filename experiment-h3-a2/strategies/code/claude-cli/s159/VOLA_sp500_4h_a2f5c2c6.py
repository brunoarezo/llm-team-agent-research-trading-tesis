import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pct_rango": (0.05, 0.45, "float"),
    "vent_rango": (10, 80, "int"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, pct_rango, vent_rango, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low
    rng_threshold = rng.rolling(window=vent_rango, min_periods=vent_rango).quantile(pct_rango)
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["range_threshold"] = rng_threshold
    out["ma"] = ma
    out["cond_range_compressed"] = rng < rng_threshold
    out["cond_uptrend"] = close > ma
    out["cond_bull_bar"] = close > open_
    return out


def generate_signals(df, pct_rango, vent_rango, ma_n, hold_bars):
    ind = indicators(df, pct_rango, vent_rango, ma_n, hold_bars)

    raw_entry = (
        ind["cond_range_compressed"]
        & ind["cond_uptrend"]
        & ind["cond_bull_bar"]
    ).fillna(False).to_numpy()

    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()
    n = len(df)

    # Construimos arrays nuevos (no vistas de df) para evitar cualquier
    # problema de escritura sobre buffers de solo lectura.
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        exited_this_bar = False

        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or close_arr[i] < entry_low:
                exits[i] = True
                in_position = False
                entry_low = np.nan
                bars_in_trade = 0
                exited_this_bar = True

        if (not in_position) and (not exited_this_bar) and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_low = low_arr[i]
            bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index, dtype=bool)
    exits_s = pd.Series(exits, index=df.index, dtype=bool)
    return entries_s, exits_s