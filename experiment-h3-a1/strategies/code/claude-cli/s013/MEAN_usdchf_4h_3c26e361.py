import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_thr": (0.10, 0.40, "float"),
    "range_mult": (1.0, 3.0, "float"),
    "atr_len": (5, 30, "int"),
    "hold_bars": (4, 30, "int"),
    "take_mult": (0.5, 3.0, "float"),
}


def _prev_week_stats(df):
    # Etiqueta cada barra con su año-semana ISO
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=df.index)

    n = len(df)
    wk_high = np.full(n, np.nan)
    wk_low = np.full(n, np.nan)
    wk_close = np.full(n, np.nan)
    wk_range = np.full(n, np.nan)
    is_first_bar_new_week = np.zeros(n, dtype=bool)

    keys = week_key.values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    # Recorremos barra a barra construyendo estadisticos de la semana
    # PREVIA ya cerrada, sin usar informacion de la semana en curso.
    cur_start = 0
    prev_high = np.nan
    prev_low = np.nan
    prev_close = np.nan
    prev_range = np.nan
    have_prev = False

    for i in range(n):
        if i == 0 or keys[i] != keys[i - 1]:
            # Nueva semana empieza en la barra i.
            if i > 0:
                # La semana anterior (cur_start..i-1) acaba de cerrar:
                # calculamos sus estadisticos, que quedan disponibles
                # solo a partir de esta barra (la primera de la nueva semana).
                seg_high = highs[cur_start:i].max()
                seg_low = lows[cur_start:i].min()
                seg_close = closes[i - 1]
                prev_high = seg_high
                prev_low = seg_low
                prev_close = seg_close
                prev_range = seg_high - seg_low
                have_prev = True
            cur_start = i
            if have_prev:
                is_first_bar_new_week[i] = True

        # A esta barra i solo le asignamos los stats de la semana YA
        # cerrada (calculados con datos hasta i-1), nunca los de su
        # propia semana en curso.
        if have_prev:
            wk_high[i] = prev_high
            wk_low[i] = prev_low
            wk_close[i] = prev_close
            wk_range[i] = prev_range

    return (
        pd.Series(wk_high, index=df.index),
        pd.Series(wk_low, index=df.index),
        pd.Series(wk_close, index=df.index),
        pd.Series(wk_range, index=df.index),
        pd.Series(is_first_bar_new_week, index=df.index),
    )


def indicators(df, pos_thr, range_mult, atr_len, hold_bars, take_mult):
    wk_high, wk_low, wk_close, wk_range, is_first_bar = _prev_week_stats(df)

    pos = (wk_close - wk_low) / wk_range.replace(0, np.nan)

    tr = (df["high"] - df["low"])
    # ATR calculado hasta la barra anterior (no incluye la barra actual).
    atr = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["wk_high"] = wk_high
    out["wk_low"] = wk_low
    out["wk_close"] = wk_close
    out["wk_range"] = wk_range
    out["pos"] = pos
    out["atr"] = atr
    out["is_first_bar_new_week"] = is_first_bar.astype(float)
    out["range_ok"] = (wk_range > range_mult * atr).astype(float)
    return out


def generate_signals(df, pos_thr, range_mult, atr_len, hold_bars, take_mult):
    ind = indicators(df, pos_thr, range_mult, atr_len, hold_bars, take_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    is_first = ind["is_first_bar_new_week"].values.astype(bool)
    pos = ind["pos"].values
    range_ok = ind["range_ok"].values.astype(bool)
    wk_close = ind["wk_close"].values
    wk_low = ind["wk_low"].values
    atr = ind["atr"].values

    in_position = False
    entry_idx = -1
    target_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close[i] > target_price
            hit_stop = close[i] < stop_price
            hit_time = bars_held >= hold_bars
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            continue

        if not is_first[i]:
            continue
        if np.isnan(pos[i]) or np.isnan(atr[i]):
            continue
        if not range_ok[i]:
            continue
        if pos[i] <= pos_thr:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            target_price = wk_close[i] + take_mult * atr[i]
            stop_price = wk_low[i] - take_mult * atr[i]

    return entries, exits