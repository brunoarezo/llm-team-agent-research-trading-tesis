import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "n_bars": (2, 12, "int"),
    "k": (1.0, 4.0, "float"),
    "exit_atr": (0.3, 2.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, atr_len, n_bars, k, exit_atr, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    ret_n = close - close.shift(n_bars)

    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    vol_median = volume.rolling(100).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n"] = ret_n
    out["close_pos"] = close_pos
    out["vol_median"] = vol_median
    out["threshold"] = -k * atr
    return out


def generate_signals(df, atr_len, n_bars, k, exit_atr, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, atr_len, n_bars, k, exit_atr, stop_atr)
    atr = ind["atr"]
    ret_n = ind["ret_n"]
    close_pos = ind["close_pos"]
    vol_median = ind["vol_median"]

    caida_anomala = ret_n < (-k * atr)
    absorcion = close_pos > (2.0 / 3.0)
    actividad_alta = volume > vol_median

    valid = atr.notna() & vol_median.notna() & close_pos.notna()

    entries = valid & caida_anomala & absorcion & actividad_alta
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    entries_vals = entries.values

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_since_entry = 0
    max_bars = int(round(n_bars * 3)) if n_bars > 0 else 5
    if max_bars < 1:
        max_bars = 1

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            price = close_vals[i]
            take_profit = entry_price + exit_atr * entry_atr
            stop_loss = entry_price - stop_atr * entry_atr

            hit_target = price >= take_profit
            hit_stop = price <= stop_loss
            timed_out = bars_since_entry >= max_bars

            if hit_target or hit_stop or timed_out:
                exits.iloc[i] = True
                in_position = False
        else:
            if entries_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_since_entry = 0
            else:
                entries.iloc[i] = False

    return entries, exits