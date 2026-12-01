import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (8, 35, "int"),
    "umbral_pos": (0.05, 0.45, "float"),
    "mult_tics": (1.0, 3.0, "float"),
    "n_salida": (5, 25, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, n_rango, umbral_pos, mult_tics, n_salida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de N barras cerradas (incluye la barra actual, ninguna futura)
    roll_min = low.rolling(n_rango).min()
    roll_max = high.rolling(n_rango).max()
    rng = roll_max - roll_min

    # Posición del cierre dentro del rango, evitando división por cero
    pos = (close - roll_min) / rng.replace(0, np.nan)

    # Expansión de actividad frente a la media de volumen del mismo rango
    vol_ma = volume.rolling(n_rango).mean()
    vol_ratio = volume / vol_ma.replace(0, np.nan)

    # Proxy causal de ATR (rango medio de N barras cerradas)
    atr = (high - low).rolling(n_rango).mean()

    # Media móvil de salida (centro del rango reciente)
    ma_salida = close.rolling(n_salida).mean()

    out = pd.DataFrame(
        {
            "pos": pos,
            "vol_ratio": vol_ratio,
            "atr": atr,
            "ma_salida": ma_salida,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, umbral_pos, mult_tics, n_salida, hold_bars):
    ind = indicators(df, n_rango, umbral_pos, mult_tics, n_salida, hold_bars)
    close = df["close"]

    caida_no_extrema = close > (close.shift(1) - 2.0 * ind["atr"])

    entries_raw = (
        (ind["pos"] < umbral_pos)
        & (ind["vol_ratio"] > mult_tics)
        & caida_no_extrema
    )
    entries_raw = entries_raw.fillna(False)

    # Extraer a arrays numpy solo para LECTURA; nunca se escribe sobre ellos.
    entries_raw_vals = entries_raw.to_numpy()
    close_vals = close.to_numpy()
    ma_vals = ind["ma_salida"].to_numpy()

    n = len(df)
    # Arrays nuevos y propios (siempre escribibles) para construir la salida.
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                entry_idx = i
                entries_arr[i] = True
        else:
            bars_held = i - entry_idx
            ma_i = ma_vals[i]
            recuperado = (not np.isnan(ma_i)) and (close_vals[i] > ma_i)
            tiempo_agotado = bars_held >= hold_bars
            if recuperado or tiempo_agotado:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits