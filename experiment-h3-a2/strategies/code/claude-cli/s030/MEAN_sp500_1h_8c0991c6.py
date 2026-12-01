import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (20, 100, "int"),          # periodo de la media móvil de referencia (horas)
    "d": (1.0, 3.5, "float"),       # desviaciones típicas de retornos exigidas para el pánico
    "v": (1.2, 4.0, "float"),       # múltiplo del volumen medio de 50 barras exigido
    "wick_frac": (0.3, 0.7, "float"),  # fracción mínima del rango que debe recuperar el cierre (vela de rechazo)
    "max_hold": (10, 60, "int"),    # barras máximas en la posición antes de salir por tiempo
}


def indicators(df, m, d, v, wick_frac, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Media móvil de referencia de m barras
    sma_m = close.rolling(window=m, min_periods=m).mean()

    # Volatilidad de retornos de 1h sobre una ventana fija de 100 barras
    ret = close.pct_change()
    ret_std = ret.rolling(window=100, min_periods=100).std()

    # Desviación del precio respecto a la media, medida en unidades de
    # desviación típica de retornos (z-score aproximado, causal)
    denom = (close * ret_std).replace(0.0, np.nan)
    deviation_z = (close - sma_m) / denom

    # Agotamiento de tics: volumen de la barra vs su media de 50 barras
    vol_ma = volume.rolling(window=50, min_periods=50).mean()
    vol_ratio = volume / vol_ma.replace(0.0, np.nan)

    # Vela de rechazo: dónde cierra el precio dentro de su propio rango
    candle_range = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / candle_range

    # Cruce del cierre por encima de la media (señal de salida por reversión)
    cross_above = (close > sma_m) & (close.shift(1) <= sma_m.shift(1))

    out = pd.DataFrame(
        {
            "sma_m": sma_m,
            "ret_std": ret_std,
            "deviation_z": deviation_z,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "cross_above": cross_above.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, d, v, wick_frac, max_hold):
    ind = indicators(df, m, d, v, wick_frac, max_hold)

    cond_a = ind["deviation_z"] < -d               # pánico: muy por debajo de la media
    cond_b = ind["vol_ratio"] > v                    # agotamiento de tics: volumen disparado
    cond_c = ind["close_pos"] > wick_frac            # vela de rechazo: cierre en la parte alta del rango

    raw_entries = (cond_a & cond_b & cond_c).fillna(False)
    cross_above = ind["cross_above"].fillna(0.0).astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    raw_entries_arr = raw_entries.to_numpy()
    cross_above_arr = cross_above.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entries_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if cross_above_arr[i] or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits