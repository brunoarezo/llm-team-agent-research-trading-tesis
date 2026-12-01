import pandas as pd
import numpy as np

WINDOW_WIDTH_H = 2
N_VOL = 14
N_VOL_LARGA = 480

PARAM_SPACE = {
    "h_ini": (8, 21, "int"),
    "k_desp": (0.4, 1.8, "float"),
    "k_pos": (0.1, 0.5, "float"),
    "q_vol": (0.5, 1.6, "float"),
    "hold_bars": (3, 14, "int"),
}


def indicators(df, h_ini, k_desp, k_pos, q_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    atrp_short = rango.rolling(window=N_VOL, min_periods=N_VOL).mean()
    atrp_long = rango.rolling(window=N_VOL_LARGA, min_periods=N_VOL_LARGA).mean()
    ret_bar = close - open_

    rango_safe = rango.where(rango > 0.0)
    close_pos = (close - low) / rango_safe

    atrp_long_safe = atrp_long.where(atrp_long > 0.0)
    vol_ratio = atrp_short / atrp_long_safe

    hour = pd.Series(np.asarray(df.index.hour, dtype=np.int64), index=df.index)
    h_end = h_ini + WINDOW_WIDTH_H
    if h_end <= 24:
        in_window = (hour >= h_ini) & (hour < h_end)
    else:
        in_window = (hour >= h_ini) | (hour < (h_end - 24))

    desp_threshold = -k_desp * atrp_short
    low_threshold = low + k_pos * rango
    stop_level = low - k_desp * atrp_short

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["atrp_short"] = atrp_short
    out["atrp_long"] = atrp_long
    out["ret_bar"] = ret_bar
    out["close_pos"] = close_pos
    out["vol_ratio"] = vol_ratio
    out["hour"] = hour
    out["in_window"] = in_window.astype(np.int64)
    out["desp_threshold"] = desp_threshold
    out["low_threshold"] = low_threshold
    out["stop_level"] = stop_level
    return out


def generate_signals(df, h_ini, k_desp, k_pos, q_vol, hold_bars):
    ind = indicators(df, h_ini, k_desp, k_pos, q_vol, hold_bars)

    n = len(df)
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()

    rango = ind["rango"].to_numpy()
    atrp_short = ind["atrp_short"].to_numpy()
    atrp_long = ind["atrp_long"].to_numpy()
    in_window = ind["in_window"].to_numpy().astype(bool)

    valid_vol = (~np.isnan(atrp_short)) & (~np.isnan(atrp_long)) & (atrp_long > 0.0)

    desplome = (close - open_) < (-k_desp * atrp_short)
    cierre_al_minimo = (close - low) <= (k_pos * rango)
    regimen_normal = atrp_short < (q_vol * atrp_long)

    entries_raw = in_window & desplome & cierre_al_minimo & regimen_normal & valid_vol
    entries_raw = np.asarray(entries_raw, dtype=bool)

    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    pos_open = False
    entry_i = -1
    sig_high = 0.0
    sig_low = 0.0
    sig_atr = 0.0

    for i in range(n):
        if pos_open:
            bars_held = i - entry_i
            if close[i] >= sig_high:
                exits_final[i] = True
                pos_open = False
            elif close[i] <= (sig_low - k_desp * sig_atr):
                exits_final[i] = True
                pos_open = False
            elif bars_held >= hold_bars:
                exits_final[i] = True
                pos_open = False
            continue

        if entries_raw[i]:
            entries_final[i] = True
            pos_open = True
            entry_i = i
            sig_high = high[i]
            sig_low = low[i]
            sig_atr = atrp_short[i] if not np.isnan(atrp_short[i]) else 0.0

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)
    return entries, exits