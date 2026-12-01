import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_atr": (1.2, 2.5, "float"),
    "n_atr": (10, 40, "int"),
    "pos_cierre": (0.25, 0.45, "float"),
    "estructura_n": (20, 80, "int"),
    "hold_bars": (2, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    a = df["high"] - df["low"]
    b = (df["high"] - prev_close).abs()
    c = (df["low"] - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, mult_atr, n_atr, pos_cierre, estructura_n, hold_bars):
    tr = _true_range(df)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    rng = df["high"] - df["low"]
    rng_ratio = rng / atr

    # posición del cierre dentro del rango de la barra (0 = en el low, 1 = en el high)
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    # mínimo estructural de las 'estructura_n' barras previas (excluye la barra actual)
    min_estructura_prev = df["low"].shift(1).rolling(estructura_n, min_periods=estructura_n).min()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["rng_ratio"] = rng_ratio
    out["close_pos"] = close_pos
    out["min_estructura_prev"] = min_estructura_prev
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, mult_atr, n_atr, pos_cierre, estructura_n, hold_bars):
    ind = indicators(df, mult_atr, n_atr, pos_cierre, estructura_n, hold_bars)

    expansion = ind["rng_ratio"] > mult_atr
    cierre_neutral = (ind["close_pos"] >= pos_cierre) & (ind["close_pos"] <= (1 - pos_cierre))
    mantiene_estructura = df["close"] > ind["min_estructura_prev"]

    signal_bar = expansion & cierre_neutral & mantiene_estructura
    signal_bar = signal_bar.fillna(False)

    # la señal se confirma con la barra YA CERRADA; se entra al cierre de esa misma
    # barra (equivalente a operar con el dato ya conocido en ese instante), sin
    # usar ninguna información de barras futuras.
    entries = signal_bar.copy()

    n = len(df)
    exits = pd.Series(False, index=df.index)
    low_signal = df["low"]
    close = df["close"]

    signal_idx = np.flatnonzero(signal_bar.to_numpy())
    hb = int(hold_bars)

    for i in signal_idx:
        stop_level = low_signal.iloc[i]
        exit_pos = None
        limit = min(i + hb, n - 1)
        for j in range(i + 1, limit + 1):
            if close.iloc[j] < stop_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        if exit_pos > i:
            exits.iloc[exit_pos] = True

    return entries, exits