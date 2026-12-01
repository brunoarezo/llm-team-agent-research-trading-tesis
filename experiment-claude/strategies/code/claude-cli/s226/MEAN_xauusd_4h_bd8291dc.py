import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "n_tics": (5, 40, "int"),
    "hold_max": (3, 30, "int"),
    "stop_sigma": (0.5, 3.0, "float"),
}


def indicators(df, n_ma, k_sigma, n_tics, hold_max, stop_sigma):
    """
    Valores continuos intermedios (todos calculados solo con información
    disponible hasta la barra actual):
      - ma: media móvil de cierres sobre n_ma barras
      - std: desviación típica de cierres sobre n_ma barras
      - lower_band: banda inferior = ma - k_sigma * std
      - vol_ma: media móvil de volumen (tics) sobre n_tics barras
      - prev_vol: volumen de la barra anterior
      - stop_ref: distancia de stop en precio (stop_sigma * std), referencia
        continua del tamaño del colchón de salida por stop
    """
    close = df["close"]
    volume = df["volume"]

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()
    std = close.rolling(window=n_ma, min_periods=n_ma).std()
    lower_band = ma - k_sigma * std

    vol_ma = volume.rolling(window=n_tics, min_periods=n_tics).mean()
    prev_vol = volume.shift(1)

    stop_ref = stop_sigma * std

    out = pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_band": lower_band,
            "vol_ma": vol_ma,
            "prev_vol": prev_vol,
            "stop_ref": stop_ref,
        },
        index=df.index,
    )
    # hold_max no altera ningún valor continuo (solo cuenta barras en la
    # gestión de salida), se mantiene como parámetro explícito por contrato.
    _ = hold_max
    return out


def generate_signals(df, n_ma, k_sigma, n_tics, hold_max, stop_sigma):
    ind = indicators(df, n_ma, k_sigma, n_tics, hold_max, stop_sigma)

    close = df["close"]
    volume = df["volume"]

    # Condición de entrada: cierre desplazado por debajo de la banda inferior
    # (flujo forzado sigue vivo) Y el volumen de tics decae frente a la barra
    # anterior Y frente a su propia media reciente (agotamiento del flujo).
    entry_raw = (
        (close < ind["lower_band"])
        & (volume < ind["prev_vol"])
        & (volume < ind["vol_ma"])
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ma_vals = ind["ma"].values
    std_vals = ind["std"].values
    entry_raw_vals = entry_raw.values

    in_position = False
    entry_bar = -1
    entry_price = np.nan
    entry_std = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw_vals[i]:
                entries[i] = True
                in_position = True
                entry_bar = i
                entry_price = close_vals[i]
                entry_std = std_vals[i]
        else:
            bars_held = i - entry_bar
            stop_level = entry_price - stop_sigma * entry_std
            cond_ma_cross_back = close_vals[i] > ma_vals[i]
            cond_hold_max = bars_held >= hold_max
            cond_stop = close_vals[i] < stop_level

            if cond_ma_cross_back or cond_hold_max or cond_stop:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_price = np.nan
                entry_std = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits