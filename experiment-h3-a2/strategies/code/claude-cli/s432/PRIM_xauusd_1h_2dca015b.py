import pandas as pd
import numpy as np

# ATR length is fixed internally (not a free parameter) at a value taken from
# the idea's own suggested range (72-480h), representative of the mid-range.
_ATR_LEN = 240

PARAM_SPACE = {
    "hora_ini_us": (10, 16, "int"),     # cubre 12,13,14
    "hora_ini_asia": (18, 23, "int"),   # cubre 21,22,23
    "caida_mult": (0.2, 2.0, "float"),  # cubre 0.4,0.7,1.0,1.4
    "hold_bars": (3, 14, "int"),        # cubre 5,7,9,11
    "stop_mult": (1.0, 4.0, "float"),   # cubre 1.5,2.0,3.0
}


def _compute_atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def _build_common(df, hora_ini_us, hora_ini_asia):
    # Ventana americana: horas [hora_ini_us, hora_ini_asia - 1] del mismo día.
    # Ventana asiática: comienza en hora_ini_asia (fin de la americana, fijo).
    hour = df.index.hour
    day = df.index.normalize()

    us_mask = (hour >= hora_ini_us) & (hour <= (hora_ini_asia - 1))
    last_us_mask = (hour == (hora_ini_asia - 1)) & us_mask

    # Apertura de la primera barra americana del día, propagada hacia
    # adelante SOLO dentro del mismo día (causal: nunca mira al futuro).
    first_open_marker = pd.Series(
        np.where(hour == hora_ini_us, df["open"].values, np.nan),
        index=df.index,
    )
    first_open = first_open_marker.groupby(day).ffill()

    us_window_return = (df["close"] - first_open) / first_open

    return hour, day, us_mask, last_us_mask, first_open, us_window_return


def indicators(df, hora_ini_us, hora_ini_asia, caida_mult, hold_bars, stop_mult):
    atr = _compute_atr(df, _ATR_LEN)
    hour, day, us_mask, last_us_mask, first_open, us_window_return = _build_common(
        df, hora_ini_us, hora_ini_asia
    )

    threshold = -caida_mult * (atr / df["close"])

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hour"] = hour
    out["first_open_us"] = first_open
    out["us_window_return"] = us_window_return
    out["threshold"] = threshold
    out["last_us_bar"] = last_us_mask.astype(float)
    return out


def generate_signals(df, hora_ini_us, hora_ini_asia, caida_mult, hold_bars, stop_mult):
    atr = _compute_atr(df, _ATR_LEN)
    hour, day, us_mask, last_us_mask, first_open, us_window_return = _build_common(
        df, hora_ini_us, hora_ini_asia
    )

    threshold = -caida_mult * (atr / df["close"])

    entry_condition = (
        last_us_mask
        & first_open.notna()
        & atr.notna()
        & (us_window_return < threshold)
    )

    n = len(df)
    close_vals = df["close"].values
    atr_vals = atr.values
    entry_idx_arr = np.where(entry_condition.values)[0]

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    last_exit_pos = -1
    for idx in entry_idx_arr:
        if idx <= last_exit_pos:
            # ya estamos dentro de una posición abierta por una señal previa
            continue
        entry_price = close_vals[idx]
        entry_atr = atr_vals[idx]
        if not np.isfinite(entry_atr):
            continue
        stop_level = entry_price - stop_mult * entry_atr
        target_exit = min(idx + hold_bars, n - 1)

        exit_pos = target_exit
        for j in range(idx + 1, target_exit + 1):
            if close_vals[j] < stop_level:
                exit_pos = j
                break

        entries[idx] = True
        exits[exit_pos] = True
        last_exit_pos = exit_pos

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s