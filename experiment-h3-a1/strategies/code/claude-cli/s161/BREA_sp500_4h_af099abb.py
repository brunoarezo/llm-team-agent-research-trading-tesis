import pandas as pd
import numpy as np


PARAM_SPACE = {
    "n_break": (10, 40, "int"),      # ventana de ruptura de maximos / base de salidas
    "n_comp": (5, 30, "int"),        # ventana del rango verdadero medio (compresion previa)
    "pct_comp": (0.1, 0.6, "float"), # percentil de compresion exigido (0-1)
    "close_loc": (0.5, 0.95, "float"),  # posicion minima del cierre dentro del rango high-low
    "hold_max": (10, 60, "int"),     # barras maximas en posicion
}


def indicators(df, n_break, n_comp, pct_comp, close_loc, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(n_comp, min_periods=n_comp).mean()
    atr_threshold = atr.rolling(250, min_periods=250).quantile(pct_comp)

    roll_max_break = close.shift(1).rolling(n_break, min_periods=n_break).max()
    breakout = close > roll_max_break

    bar_range = (high - low).replace(0.0, np.nan)
    close_loc_ratio = ((close - low) / bar_range).fillna(0.0)

    exit_n = max(1, n_break // 2)
    roll_min_exit = close.shift(1).rolling(exit_n, min_periods=exit_n).min()
    sma_exit = close.rolling(n_break, min_periods=n_break).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_comp"] = atr
    out["atr_comp_threshold"] = atr_threshold
    out["roll_max_break"] = roll_max_break
    out["breakout_raw"] = breakout.astype(float)
    out["close_loc_ratio"] = close_loc_ratio
    out["roll_min_exit"] = roll_min_exit
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, n_break, n_comp, pct_comp, close_loc, hold_max):
    ind = indicators(df, n_break, n_comp, pct_comp, close_loc, hold_max)
    close = df["close"]

    # Compresion medida ANTES de la barra de ruptura: se desplaza un periodo
    # para no incluir el rango verdadero de la propia barra de ruptura.
    atr_prev = ind["atr_comp"].shift(1)
    atr_threshold_prev = ind["atr_comp_threshold"].shift(1)
    compressed_prev = atr_prev < atr_threshold_prev

    breakout = ind["breakout_raw"].astype(bool)
    close_in_upper_decile = ind["close_loc_ratio"] >= close_loc

    raw_entry = breakout & compressed_prev & close_in_upper_decile
    raw_entry = raw_entry.fillna(False)

    exit_channel = (close < ind["roll_min_exit"]).fillna(False)
    exit_sma = (close < ind["sma_exit"]).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_arr = raw_entry.to_numpy()
    exit_channel_arr = exit_channel.to_numpy()
    exit_sma_arr = exit_sma.to_numpy()

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exit_channel_arr[i] or exit_sma_arr[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits