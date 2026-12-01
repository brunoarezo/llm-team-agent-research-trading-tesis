import pandas as pd
import numpy as np


PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # ventana para el rango medio (tr = high-low)
    "mult_exp": (1.2, 4.0, "float"),  # multiplicador de expansion de rango exigido
    "tendencia_n": (20, 200, "int"),  # ventana de la SMA de estructura larga
    "pos_umbral": (0.15, 0.5, "float"),  # umbral de cierre en la parte baja del rango
    "hold_max": (3, 30, "int"),       # barras 4h maximas en la posicion
}


def indicators(df, atr_n, mult_exp, tendencia_n, pos_umbral, hold_max):
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    tr = high - low
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    # media del rango calculada con barras hasta la anterior (sin la barra actual)
    atr_prev = atr.shift(1)

    rng = high - low
    close_pos = (close - low) / rng.replace(0.0, np.nan)

    sma_trend = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()

    expansion_ratio = tr / atr_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr_prev"] = atr_prev
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["sma_trend"] = sma_trend
    out["mult_exp"] = mult_exp
    out["pos_umbral"] = pos_umbral
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, atr_n, mult_exp, tendencia_n, pos_umbral, hold_max):
    ind = indicators(df, atr_n, mult_exp, tendencia_n, pos_umbral, hold_max)

    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)

    tr = ind["tr"]
    atr_prev = ind["atr_prev"]
    close_pos = ind["close_pos"]
    sma_trend = ind["sma_trend"]

    signal_raw = (
        (tr > mult_exp * atr_prev)
        & (close_pos < pos_umbral)
        & (close > sma_trend)
    ).fillna(False)

    n = len(df)
    # Arrays nuevos y con copia propia: nunca se escribe sobre la memoria de df.
    close_arr = close.to_numpy(dtype=float, copy=True)
    high_arr = high.to_numpy(dtype=float, copy=True)
    low_arr = low.to_numpy(dtype=float, copy=True)
    atr_prev_arr = atr_prev.to_numpy(dtype=float, copy=True)
    signal_arr = signal_raw.to_numpy(dtype=bool, copy=True)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    sig_high = np.nan
    sig_low = np.nan
    atr_at_entry = np.nan
    bars_held = 0
    hold_max_int = int(hold_max)

    for i in range(n):
        if in_pos:
            bars_held += 1
            do_exit = False

            if close_arr[i] > sig_high:
                do_exit = True
            elif bars_held >= hold_max_int:
                do_exit = True
            elif not np.isnan(atr_at_entry) and close_arr[i] < (sig_low - 0.5 * atr_at_entry):
                do_exit = True

            if do_exit:
                exits[i] = True
                in_pos = False
                sig_high = np.nan
                sig_low = np.nan
                atr_at_entry = np.nan
                bars_held = 0
        else:
            if signal_arr[i] and not np.isnan(atr_prev_arr[i]):
                entries[i] = True
                in_pos = True
                sig_high = high_arr[i]
                sig_low = low_arr[i]
                atr_at_entry = atr_prev_arr[i]
                bars_held = 0

    entries_out = pd.Series(entries, index=df.index)
    exits_out = pd.Series(exits, index=df.index)
    return entries_out, exits_out