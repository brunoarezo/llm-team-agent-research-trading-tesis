import pandas as pd
import numpy as np

PARAM_SPACE = {
    "box_bars": (15, 90, "int"),
    "pullback_atr_max": (0.3, 3.5, "float"),
    "hold_bars": (8, 70, "int"),
    "atr_len": (10, 35, "int"),
}


def _atr(df, atr_len):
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
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, box_bars, pullback_atr_max, hold_bars, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr = _atr(df, atr_len)

    # HH: máximo de los box_bars máximos previos (sin incluir la barra actual)
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    hh = prev_high.rolling(box_bars, min_periods=box_bars).max()

    # Índice (posición) de la barra que marcó ese máximo, dentro de la ventana previa.
    n = len(df)
    idx = np.arange(n)
    hh_pos_rel = prev_high.rolling(box_bars, min_periods=box_bars).apply(
        lambda arr: float(np.argmax(arr.values)), raw=False
    )
    # posición absoluta de la barra del máximo (dentro de la ventana que termina en i-1)
    window_end_pos = idx - 1  # índice de la última barra incluida en la ventana (shift(1))
    window_start_pos = window_end_pos - box_bars + 1
    hh_bar_pos = window_start_pos + hh_pos_rel

    # DD: retroceso máximo desde la barra del máximo hasta la barra actual (excluyendo actual),
    # medido como HH - mínimo de los mínimos desde esa barra en adelante.
    min_since_hh = pd.Series(np.nan, index=df.index)
    base_low = pd.Series(np.nan, index=df.index)
    for i in range(n):
        pos = hh_bar_pos.iloc[i] if i < len(hh_bar_pos) else np.nan
        if np.isnan(pos):
            continue
        pos = int(pos)
        if pos < 0 or pos > i - 1:
            continue
        # tramo entre la barra del máximo (pos) y la barra previa a la actual (i-1)
        segment_low = low.iloc[pos : i]
        if len(segment_low) == 0:
            continue
        min_since_hh.iloc[i] = segment_low.min()
        base_low.iloc[i] = segment_low.min()

    dd = hh - min_since_hh
    dd_atr = dd / atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hh"] = hh
    out["dd"] = dd
    out["dd_atr"] = dd_atr
    out["base_low"] = base_low
    return out


def generate_signals(df, box_bars, pullback_atr_max, hold_bars, atr_len):
    ind = indicators(df, box_bars, pullback_atr_max, hold_bars, atr_len)
    close = df["close"]

    hh = ind["hh"]
    dd_atr = ind["dd_atr"]
    base_low = ind["base_low"]

    valid = hh.notna() & dd_atr.notna() & base_low.notna()

    entry_condition = valid & (close > hh) & (dd_atr <= pullback_atr_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    stop_level = np.nan

    for i in range(n):
        if not in_position:
            if entry_condition.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                stop_level = base_low.iloc[i]
        else:
            bars_held = i - entry_i
            hit_stop = close.iloc[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                stop_level = np.nan

    return entries, exits