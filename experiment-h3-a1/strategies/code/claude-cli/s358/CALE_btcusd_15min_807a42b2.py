import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (4, 20, "int"),
    "n_vol": (20, 100, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "k_objetivo": (0.5, 3.0, "float"),
    "hold_bars": (48, 192, "int"),
}


def indicators(df, n_caida, n_vol, k_caida, k_objetivo, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_ret = close.pct_change()
    vol = bar_ret.rolling(n_vol, min_periods=n_vol).std()

    caida_ret = close.pct_change(n_caida)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    is_weekend = pd.Series(
        df.index.dayofweek >= 5, index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["vol"] = vol
    out["caida_ret"] = caida_ret
    out["close_pos"] = close_pos
    out["is_weekend"] = is_weekend.astype(float)
    out["caida_threshold"] = -k_caida * vol
    out["objetivo_threshold"] = k_objetivo * vol
    return out


def generate_signals(df, n_caida, n_vol, k_caida, k_objetivo, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_ret = close.pct_change()
    vol = bar_ret.rolling(n_vol, min_periods=n_vol).std()
    caida_ret = close.pct_change(n_caida)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    is_weekend = pd.Series(df.index.dayofweek >= 5, index=df.index)

    cond_weekend = is_weekend
    cond_caida = caida_ret < (-k_caida * vol)
    cond_close_pos = close_pos > 0.5

    raw_entry = cond_weekend & cond_caida & cond_close_pos
    raw_entry = raw_entry.fillna(False)

    # Evaluado sobre barras cerradas y desplazadas una barra
    entry_signal = raw_entry.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    vol_vals = vol.values
    entry_sig_vals = entry_signal.values

    k_stop = k_caida  # reutiliza la misma escala de riesgo que detecta la cascada
    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            cur_vol = vol_vals[entry_idx]
            if not np.isnan(entry_price) and entry_price != 0 and not np.isnan(cur_vol):
                ret_since_entry = (close_vals[i] / entry_price) - 1.0
            else:
                ret_since_entry = 0.0

            hit_target = (not np.isnan(cur_vol)) and (ret_since_entry > k_objetivo * cur_vol)
            hit_stop = (not np.isnan(cur_vol)) and (ret_since_entry < -k_stop * cur_vol)
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits