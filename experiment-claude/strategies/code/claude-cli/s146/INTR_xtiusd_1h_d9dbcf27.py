import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "vol_lookback": (10, 60, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_entrada, vol_lookback, hold_bars):
    idx = pd.DatetimeIndex(df.index)
    hour = pd.Series(idx.hour, index=df.index)

    # Mediana de volumen de tics de las ultimas vol_lookback barras cerradas
    # (ventana inclusiva de la barra actual: en el momento en que la barra
    # cierra, su propio volumen ya es un dato conocido).
    vol_median = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).median()

    # Minimo de las ultimas 3 barras cerradas (incluye la barra actual).
    low_min3 = df["low"].rolling(3, min_periods=3).min()

    # Minimo de las 2 barras previas a una hipotetica entrada en la barra
    # siguiente (excluye la barra actual): usado para el stop estructural.
    low_min2_prev = df["low"].rolling(2, min_periods=2).min()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["volume"] = df["volume"]
    out["vol_median"] = vol_median
    out["low_min3"] = low_min3
    out["low_min2_prev"] = low_min2_prev
    out["close"] = df["close"]
    return out


def generate_signals(df, hora_entrada, vol_lookback, hold_bars):
    ind = indicators(df, hora_entrada, vol_lookback, hold_bars)

    cond_hour = ind["hour"] == hora_entrada
    cond_vol = df["volume"] > ind["vol_median"]
    cond_no_caida_libre = df["close"] > ind["low_min3"]

    signal_barra_cerrada = (cond_hour & cond_vol & cond_no_caida_libre).fillna(False)

    # La entrada se ejecuta al abrir la barra siguiente a la señal.
    entries = signal_barra_cerrada.shift(1).fillna(False).astype(bool)

    n = len(df)
    low = df["low"].to_numpy()
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries.to_numpy())[0]

    for i in entry_positions:
        if i < 2:
            continue  # no hay 2 barras previas suficientes para el stop

        stop_level = min(low[i - 2], low[i - 1])

        exit_pos = None
        limite = min(n - 1, i + hold_bars)
        for j in range(i, limite + 1):
            if low[j] < stop_level:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = limite

        exits.iloc[exit_pos] = True

    return entries, exits