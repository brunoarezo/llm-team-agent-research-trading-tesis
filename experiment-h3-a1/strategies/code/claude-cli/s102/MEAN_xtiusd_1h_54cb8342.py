import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "range_mult": (1.0, 4.0, "float"),
    "close_pos": (0.05, 0.5, "float"),
    "confirm_mult": (0.0, 1.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, range_mult, close_pos, confirm_mult, hold_max):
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
    atr = tr.rolling(atr_n).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    close_position = (close - low) / bar_range
    close_position = close_position.where(bar_range > 0, np.nan)

    sma = close.rolling(atr_n).mean()

    bar_return = close.pct_change(1)
    sma_return = sma.pct_change(1)

    confirm_gap = sma_return - confirm_mult * bar_return

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_ratio": range_ratio,
            "close_position": close_position,
            "sma": sma,
            "bar_return": bar_return,
            "sma_return": sma_return,
            "confirm_gap": confirm_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, range_mult, close_pos, confirm_mult, hold_max):
    ind = indicators(df, atr_n, range_mult, close_pos, confirm_mult, hold_max)

    close = df["close"]
    low = df["low"]
    atr = ind["atr"]
    sma = ind["sma"]

    raw_signal = (
        (ind["range_ratio"] > range_mult)
        & (ind["close_position"] <= close_pos)
        & (ind["confirm_gap"] > 0)
    )
    raw_signal = raw_signal.fillna(False)

    # La condición se evalúa sobre la barra ya cerrada; la entrada ocurre
    # en la apertura de la barra siguiente.
    entry_signal = raw_signal.shift(1).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    stop_level = np.nan

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    sma_vals = sma.values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if i >= 1 and entry_signal_vals[i]:
                signal_i = i - 1
                sig_atr = atr_vals[signal_i]
                sig_low = low_vals[signal_i]
                if not np.isnan(sig_atr) and not np.isnan(sig_low) and not np.isnan(sma_vals[i]):
                    entries.iloc[i] = True
                    in_position = True
                    bars_held = 0
                    stop_level = sig_low - 0.5 * sig_atr
        else:
            bars_held += 1
            price = close_vals[i]
            sma_now = sma_vals[i]

            exit_by_sma = (not np.isnan(sma_now)) and (price > sma_now)
            exit_by_time = bars_held >= hold_max
            exit_by_stop = (not np.isnan(stop_level)) and (price < stop_level)

            if exit_by_sma or exit_by_time or exit_by_stop:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                stop_level = np.nan

    return entries, exits