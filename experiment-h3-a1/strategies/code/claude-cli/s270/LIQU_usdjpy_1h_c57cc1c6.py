import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 20, "int"),
    "caida_umbral": (1.0, 4.0, "float"),
    "base_len": (10, 60, "int"),
    "tic_umbral": (1.2, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_barras, caida_umbral, base_len, tic_umbral, hold_max):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Retorno sobre n_barras cerradas (no usa datos futuros: shift positivo)
    ret_n = close / close.shift(n_barras) - 1.0

    # Desviación típica del retorno sobre su propia ventana reciente (causal)
    ret_std = ret_n.rolling(base_len).std()

    # Expansión de actividad de tics respecto a su propia base reciente
    vol_ma = volume.rolling(base_len).mean()
    tic_ratio = volume / vol_ma

    # Media móvil usada como nivel de recuperación para la salida
    ma_exit = close.rolling(n_barras * 2).mean()

    # Señal de absorción: cuánto se ha alejado el cierre de su propio mínimo
    close_above_low = close - low

    umbral_caida_dinamico = -caida_umbral * ret_std

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "ret_std": ret_std,
            "umbral_caida_dinamico": umbral_caida_dinamico,
            "tic_ratio": tic_ratio,
            "ma_exit": ma_exit,
            "close_above_low": close_above_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras, caida_umbral, base_len, tic_umbral, hold_max):
    ind = indicators(df, n_barras, caida_umbral, base_len, tic_umbral, hold_max)

    close = df["close"]
    low = df["low"]

    cond_caida = ind["ret_n"] < ind["umbral_caida_dinamico"]
    cond_tics = ind["tic_ratio"] > tic_umbral
    cond_absorcion = ind["close_above_low"] > 0.0

    entry_cond = (cond_caida & cond_tics & cond_absorcion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ma_exit = ind["ma_exit"]

    in_position = False
    entry_low = None
    bars_held = 0

    close_vals = close.values
    low_vals = low.values
    ma_exit_vals = ma_exit.values
    entry_cond_vals = entry_cond.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_low = low_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            ma_val = ma_exit_vals[i]
            if not np.isnan(ma_val) and close_vals[i] > ma_val:
                exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if low_vals[i] < entry_low:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_low = None
                bars_held = 0

    return entries, exits