import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_breakout": (10, 30, "int"),
    "m_vol": (10, 40, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "rango_tercio": (0.55, 0.85, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_breakout, m_vol, vol_mult, rango_tercio, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    n_breakout = int(n_breakout)
    m_vol = int(m_vol)

    # Máximo de las N barras previas (excluye la barra actual)
    prev_high_max = high.shift(1).rolling(window=n_breakout, min_periods=n_breakout).max()

    # Mediana de volumen (tics) de las M barras previas (excluye la barra actual)
    prev_vol_median = volume.shift(1).rolling(window=m_vol, min_periods=m_vol).median()

    # Ratio de participación de la barra actual respecto a la mediana previa
    vol_ratio = volume / prev_vol_median

    # Posición del cierre dentro del rango propio de la barra
    bar_range = (high - low).replace(0, np.nan)
    close_pos = (close - low) / bar_range

    # Mínimo de las últimas N/2 barras (para la salida), excluyendo la barra actual
    n_exit = max(1, int(round(n_breakout / 2)))
    prev_low_min = low.shift(1).rolling(window=n_exit, min_periods=n_exit).min()

    out = pd.DataFrame(index=df.index)
    out["prev_high_max"] = prev_high_max
    out["prev_vol_median"] = prev_vol_median
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["prev_low_min"] = prev_low_min
    return out


def generate_signals(df, n_breakout, m_vol, vol_mult, rango_tercio, hold_max):
    ind = indicators(df, n_breakout, m_vol, vol_mult, rango_tercio, hold_max)
    close = df["close"]

    breakout_cond = close > ind["prev_high_max"]
    vol_cond = ind["vol_ratio"] > vol_mult
    pos_cond = ind["close_pos"] >= rango_tercio

    raw_entry = breakout_cond & vol_cond & pos_cond
    raw_entry = raw_entry.fillna(False)

    # Entrada en la barra siguiente a la señal (evita usar el cierre de la
    # barra actual para operar dentro de ella misma).
    entries = raw_entry.shift(1, fill_value=False)

    exit_level_cond = (close < ind["prev_low_min"]).fillna(False)
    exit_level = exit_level_cond.shift(1, fill_value=False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_level_arr = exit_level.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    hold_max_int = int(hold_max)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_level_arr[i] or bars_in_trade >= hold_max_int:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                # No permitir reentrada en la misma barra de salida
                continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits