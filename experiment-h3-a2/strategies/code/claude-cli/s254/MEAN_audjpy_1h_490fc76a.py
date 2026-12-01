import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hour_start": (18, 23, "int"),
    "hour_len": (4, 12, "int"),
    "ma_n": (10, 60, "int"),
    "ext_k": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _in_window(idx_hour, hour_start, hour_len):
    # Ventana horaria circular [hour_start, hour_start+hour_len) mod 24
    offset = (idx_hour - hour_start) % 24
    return offset < hour_len


def indicators(df, hour_start, hour_len, ma_n, ext_k, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    atr = _atr(df, atr_n)

    # Desplazamiento a la baja medido en ATR (positivo => por debajo de la media)
    dist_atr = (ma - close) / atr.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    rev_pos = (close - low) / rng

    hours = pd.Series(df.index.hour, index=df.index)
    in_window = _in_window(hours, hour_start, hour_len)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["dist_atr"] = dist_atr
    out["rev_pos"] = rev_pos
    out["in_window"] = in_window.astype(float)
    return out


def generate_signals(df, hour_start, hour_len, ma_n, ext_k, atr_n):
    ind = indicators(df, hour_start, hour_len, ma_n, ext_k, atr_n)

    close = df["close"]
    ma = ind["ma"]
    dist_atr = ind["dist_atr"]
    rev_pos = ind["rev_pos"]
    in_window = ind["in_window"] > 0.5

    extension_ok = dist_atr >= ext_k
    exhaustion_ok = rev_pos > (1.0 / 3.0)

    signal_bar = in_window & extension_ok & exhaustion_ok
    signal_bar = signal_bar.fillna(False)

    # Entrada en la apertura de la barra siguiente a la señal
    entries = signal_bar.shift(1).fillna(False)

    valid = ma.notna() & dist_atr.notna() & rev_pos.notna()
    entries = entries & valid.shift(1).fillna(False)

    hold_max = max(4, hour_len)
    k_stop = max(1.0, ext_k + 1.0)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma.to_numpy()
    atr_arr = ind["atr"].to_numpy()
    n = len(df)

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_ma = (not np.isnan(ma_arr[i])) and (close_arr[i] >= ma_arr[i])
            hit_stop = (
                not np.isnan(entry_atr)
                and not np.isnan(entry_price)
                and close_arr[i] < (entry_price - k_stop * entry_atr)
            )
            hit_time = bars_held >= hold_max

            if hit_ma or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            bars_held = 0

    exits = pd.Series(exits, index=df.index)

    return entries, exits