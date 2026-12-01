import pandas as pd
import numpy as np

PARAM_SPACE = {
    "level_lookback": (20, 150, "int"),
    "min_touches": (2, 6, "int"),
    "touch_tol_atr": (0.05, 0.8, "float"),
    "atr_stop_mult": (0.3, 2.0, "float"),
    "atr_target_mult": (0.8, 3.5, "float"),
}


def _atr(df, period=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, level_lookback, min_touches, touch_tol_atr, atr_stop_mult, atr_target_mult):
    close = df["close"]
    high = df["high"]
    volume = df["volume"]

    atr = _atr(df, 14)

    # Nivel H: máximo de los cierres de las últimas level_lookback barras, excluida la actual.
    H = close.shift(1).rolling(level_lookback, min_periods=level_lookback).max()

    # Umbral de distancia para contar un toque.
    tol = touch_tol_atr * atr

    # Para contar toques dentro de la ventana [t-level_lookback, t-1], usamos una
    # función auxiliar por barra: una barra pasada j es "toque" si
    # H(t) - high(j) <= tol(t)  y  close(j) < H(t) (rechazo).
    # Como H(t) y tol(t) son constantes conocidas en t, aproximamos contando,
    # para cada barra t, cuántas barras de la ventana cumplen la condición usando
    # una suma rodante sobre una serie indicadora construida con datos ya pasados.
    n = len(df)
    touches = np.zeros(n)
    high_vals = high.values
    close_vals = close.values
    H_vals = H.values
    tol_vals = tol.values

    for i in range(n):
        h_i = H_vals[i]
        tol_i = tol_vals[i]
        if np.isnan(h_i) or np.isnan(tol_i) or i < level_lookback:
            touches[i] = np.nan
            continue
        start = i - level_lookback
        end = i  # excluye la barra actual i
        window_high = high_vals[start:end]
        window_close = close_vals[start:end]
        cond = (h_i - window_high <= tol_i) & (window_close < h_i)
        touches[i] = cond.sum()

    touches_s = pd.Series(touches, index=df.index)

    vol_median = volume.shift(1).rolling(level_lookback, min_periods=level_lookback).median()

    out = pd.DataFrame({
        "level_H": H,
        "atr": atr,
        "touch_count": touches_s,
        "vol_median": vol_median,
        "volume": volume,
        "close": close,
    }, index=df.index)
    return out


def generate_signals(df, level_lookback, min_touches, touch_tol_atr, atr_stop_mult, atr_target_mult):
    ind = indicators(df, level_lookback, min_touches, touch_tol_atr, atr_stop_mult, atr_target_mult)

    close = df["close"]
    high = df["high"]

    H = ind["level_H"]
    atr = ind["atr"]
    touch_count = ind["touch_count"]
    vol_median = ind["vol_median"]
    volume = df["volume"]

    breakout = close > H
    enough_touches = touch_count >= min_touches
    vol_confirm = volume > vol_median

    entries_raw = breakout & enough_touches & vol_confirm
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    stop_level = np.nan
    target_level = np.nan

    close_vals = close.values
    high_vals = high.values
    atr_vals = atr.values
    H_vals = H.values
    entries_raw_vals = entries_raw.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            hit_target = high_vals[i] >= target_level
            hit_stop = close_vals[i] < stop_level
            if hit_target or hit_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                stop_level = np.nan
                target_level = np.nan
            continue

        if entries_raw_vals[i]:
            a = atr_vals[i]
            h_level = H_vals[i]
            if np.isnan(a) or np.isnan(h_level):
                continue
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            stop_level = h_level - atr_stop_mult * a
            target_level = entry_price + atr_target_mult * a

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits