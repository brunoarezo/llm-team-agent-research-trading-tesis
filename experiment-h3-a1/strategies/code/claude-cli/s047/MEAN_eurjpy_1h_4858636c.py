import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, k, atr_n, hold_bars, tp_atr):
    close = df["close"]
    hour = df.index.hour

    atr = _atr(df, atr_n)
    atr_rel = atr / close

    is_asia = (hour >= 23) | (hour < 7)
    is_close_bar = (hour == 7)

    # Precio de referencia: último cierre disponible con hora == 23 (arrastrado hacia adelante)
    close_at_23 = close.where(hour == 23)
    close_at_23_ffill = close_at_23.ffill()

    # ret_asia se materializa solo en la barra de cierre de sesión (hora==7),
    # usando el cierre de esa misma barra frente al cierre de las 23 previas.
    ret_asia_raw = close / close_at_23_ffill - 1.0
    ret_asia = ret_asia_raw.where(is_close_bar)
    ret_asia = ret_asia.ffill()
    # Evitar arrastrar un valor de una sesión anterior antes de que exista el primero
    ret_asia = ret_asia.where(ret_asia.notna(), np.nan)

    threshold = -k * atr_rel

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_rel"] = atr_rel
    out["ret_asia"] = ret_asia
    out["threshold"] = threshold
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_asia"] = is_asia.astype(float)
    return out


def generate_signals(df, k, atr_n, hold_bars, tp_atr):
    close = df["close"]
    n = len(df)

    ind = indicators(df, k, atr_n, hold_bars, tp_atr)
    ret_asia = ind["ret_asia"]
    atr_rel = ind["atr_rel"]
    is_close_bar = ind["is_close_bar"].astype(bool)

    close_arr = close.to_numpy()
    ret_asia_arr = ret_asia.to_numpy()
    atr_rel_arr = atr_rel.to_numpy()
    is_close_bar_arr = is_close_bar.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = is_close_bar_arr & ~np.isnan(ret_asia_arr) & ~np.isnan(atr_rel_arr)
    long_signal = valid & (ret_asia_arr < -k * atr_rel_arr)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            ref_atr_rel = atr_rel_arr[entry_idx] if not np.isnan(atr_rel_arr[entry_idx]) else 0.0
            ret_since_entry = close_arr[i] / entry_price - 1.0 if entry_price != 0 else 0.0
            tp_hit = ret_since_entry > tp_atr * ref_atr_rel
            time_hit = bars_held >= hold_bars

            if tp_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                continue

        if (not in_position) and long_signal[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s