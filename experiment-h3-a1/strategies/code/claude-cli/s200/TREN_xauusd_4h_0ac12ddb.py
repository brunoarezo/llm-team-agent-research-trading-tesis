import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),    # ancho del canal de ruptura de entrada
    "ma_n": (10, 80, "int"),          # longitud de la media larga de tendencia
    "slope_lag": (3, 20, "int"),      # barras atrás para medir la pendiente de la media
    "exit_n": (3, 30, "int"),         # ancho del canal de salida (más corto que el de entrada)
    "hold_max": (10, 120, "int"),     # techo de barras en posición
}


def indicators(df, donchian_n, ma_n, slope_lag, exit_n, hold_max):
    close = df["close"]

    # Máximo de las donchian_n barras cerradas ANTERIORES (excluye la barra actual).
    donchian_high = close.shift(1).rolling(window=donchian_n, min_periods=donchian_n).max()

    # Media simple larga y su valor slope_lag barras atrás -> pendiente.
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    ma_lagged = ma.shift(slope_lag)
    ma_slope = ma - ma_lagged

    # Mínimo de las exit_n barras cerradas ANTERIORES (canal de salida, más corto).
    exit_low = close.shift(1).rolling(window=exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "ma": ma,
            "ma_slope": ma_slope,
            "exit_low": exit_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, ma_n, slope_lag, exit_n, hold_max):
    ind = indicators(df, donchian_n, ma_n, slope_lag, exit_n, hold_max)
    close = df["close"]

    raw_entry = (close > ind["donchian_high"]) & (ind["ma_slope"] > 0)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    # Arrays propios y con permiso de escritura: nunca reutilizamos .values de
    # un objeto pandas (esas vistas pueden venir marcadas solo-lectura).
    close_arr = np.asarray(close, dtype=float).copy()
    exit_low_arr = np.asarray(ind["exit_low"], dtype=float).copy()
    raw_entry_arr = np.asarray(raw_entry, dtype=bool).copy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_signal = False

            exit_ref = exit_low_arr[i]
            if not np.isnan(exit_ref) and close_arr[i] < exit_ref:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True

            if exit_signal:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits