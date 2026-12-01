import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (20, 80, "int"),
    "n_bars": (2, 6, "int"),
    "k_entry": (1.5, 4.0, "float"),
    "k_exit": (0.5, 2.0, "float"),
    "hold_max": (4, 16, "int"),
}


def indicators(df, atr_period, n_bars, k_entry, k_exit, hold_max):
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

    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    # desplazado una barra para usar solo información de barras cerradas previas
    atr_shifted = atr.shift(1)

    cum_return = close - close.shift(n_bars)
    cum_return_shifted = cum_return.shift(1)

    norm_move = cum_return_shifted / atr_shifted

    bar_range = high - low
    close_pos = close - low
    close_pos_shifted = close_pos.shift(1)
    bar_range_shifted = bar_range.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr_shifted
    out["cum_return"] = cum_return_shifted
    out["norm_move"] = norm_move
    out["close_pos_ratio"] = close_pos_shifted / bar_range_shifted
    return out


def generate_signals(df, atr_period, n_bars, k_entry, k_exit, hold_max):
    ind = indicators(df, atr_period, n_bars, k_entry, k_exit, hold_max)

    norm_move = ind["norm_move"]
    close_pos_ratio = ind["close_pos_ratio"]
    atr = ind["atr"]

    entry_condition = (norm_move < -k_entry) & (close_pos_ratio <= 0.25)
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = (
                not np.isnan(entry_atr)
                and close[i] >= entry_price + k_exit * entry_atr
            )
            timed_out = bars_in_trade >= hold_max
            if recovered or timed_out:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iat[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                bars_in_trade = 0

    return entries, exits