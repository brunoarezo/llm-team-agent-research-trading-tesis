import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_atr": (0.5, 3.0, "float"),
    "atr_window": (10, 80, "int"),
    "vol_ratio": (0.4, 1.2, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window).mean()


def indicators(df, caida_atr, atr_window, vol_ratio, hold_bars, stop_atr):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr = _atr(df, atr_window)
    atr_shifted = atr.shift(2)  # ATR al inicio de la secuencia de 2 barras

    vol_ma = volume.rolling(atr_window).mean().shift(1)

    bar1_down = (close.shift(1) < open_.shift(1))
    bar2_down = (close.shift(0) < open_.shift(0))

    ret_bar1 = (close.shift(1) - open_.shift(1)) / open_.shift(1)
    ret_bar2 = (close - open_) / open_
    cum_return_2bar = ret_bar1 + ret_bar2

    caida_threshold = -caida_atr * (atr_shifted / open_)

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    vol_contraction = volume / vol_ma

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_ma"] = vol_ma
    out["vol_contraction"] = vol_contraction
    out["bar1_down"] = bar1_down.astype(float)
    out["bar2_down"] = bar2_down.astype(float)
    out["cum_return_2bar"] = cum_return_2bar
    out["caida_threshold"] = caida_threshold
    out["close_position"] = close_position
    out["seq_high"] = pd.concat([high.shift(1), high], axis=1).max(axis=1)
    out["seq_low"] = pd.concat([low.shift(1), low], axis=1).min(axis=1)

    return out


def generate_signals(df, caida_atr, atr_window, vol_ratio, hold_bars, stop_atr):
    ind = indicators(df, caida_atr, atr_window, vol_ratio, hold_bars, stop_atr)
    close = df["close"]

    bar1_down = ind["bar1_down"] == 1.0
    bar2_down = ind["bar2_down"] == 1.0
    capitulation = bar1_down & bar2_down & (ind["cum_return_2bar"] < ind["caida_threshold"])

    vol_contracted = ind["vol_contraction"] < vol_ratio

    tail_rejected = ind["close_position"] > 0.25

    entry_signal = capitulation & vol_contracted & tail_rejected
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    seq_high_at_entry = np.nan
    seq_low_at_entry = np.nan

    seq_high_arr = ind["seq_high"].values
    seq_low_arr = ind["seq_low"].values
    atr_arr = ind["atr"].values
    close_arr = close.values
    entry_signal_arr = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                in_position = True
                entry_idx = i
                seq_high_at_entry = seq_high_arr[i]
                seq_low_at_entry = seq_low_arr[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            stop_atr_val = atr_arr[i - 1] if i - 1 >= 0 else np.nan

            cond_target = close_arr[i] > seq_high_at_entry
            cond_time = bars_held >= hold_bars
            cond_stop = (
                not np.isnan(stop_atr_val)
                and not np.isnan(seq_low_at_entry)
                and close_arr[i] < (seq_low_at_entry - stop_atr * stop_atr_val)
            )

            if cond_target or cond_time or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                seq_high_at_entry = np.nan
                seq_low_at_entry = np.nan

    return entries, exits