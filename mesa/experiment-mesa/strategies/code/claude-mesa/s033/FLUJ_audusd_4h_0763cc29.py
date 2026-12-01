import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (8, 16, "int"),
    "rng_max": (1.3, 2.3, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, w, rng_max):
    w = int(w)

    tr = _true_range(df)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    close_t = df["close"]
    close_tw = df["close"].shift(w)

    # ATR calculado hasta la barra anterior a la ventana, sin solaparla:
    # usamos el ATR ya cerrado en t-w (no incluye barras dentro de la ventana [t-w+1, t]).
    atr_ref = atr20.shift(w)

    magnitud = close_t - close_tw - 1.0 * atr_ref

    # Rango verdadero máximo dentro de la ventana de w barras (incluye la barra de decisión).
    tr_max_window = tr.rolling(window=w, min_periods=w).max()
    textura_margen = (rng_max * atr_ref) - tr_max_window

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["atr_ref"] = atr_ref
    out["close_tw"] = close_tw
    out["magnitud"] = magnitud
    out["tr"] = tr
    out["tr_max_window"] = tr_max_window
    out["textura_margen"] = textura_margen

    return out


def generate_signals(df, w, rng_max):
    w = int(w)

    ind = indicators(df, w, rng_max)

    magnitud_ok = ind["magnitud"] >= 0
    textura_ok = ind["textura_margen"] >= 0

    valid = ind["atr_ref"].notna() & ind["close_tw"].notna() & ind["tr_max_window"].notna()

    entry_signal = magnitud_ok & textura_ok & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr_ref = ind["atr_ref"].to_numpy()
    entry_sig_arr = entry_signal.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan
    stop_price = np.nan
    target_price = np.nan

    HOLD_BARS = 14
    STOP_MULT = 2.0
    TARGET_MULT = 1.5

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            exit_now = False

            if close[i] < stop_price:
                exit_now = True
            elif close[i] > target_price:
                exit_now = True
            elif bars_held >= HOLD_BARS:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                stop_price = np.nan
                target_price = np.nan
                continue

        if not in_position and entry_sig_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]
            entry_atr = atr_ref[i]
            stop_price = entry_price - STOP_MULT * entry_atr
            target_price = entry_price + TARGET_MULT * entry_atr

    return entries, exits