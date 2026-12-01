import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 80, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_stop": (2.0, 5.0, "float"),
    "max_hold": (10, 100, "int"),
    "frac_min": (0.0, 0.4, "float"),
}


def indicators(df, ma_n, k_entrada, k_stop, max_hold, frac_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media y desviación calculadas con datos hasta la barra anterior
    # (shift(1)) para que la barra de la señal nunca use su propio cierre
    # dentro de la ventana de cálculo.
    ma = close.rolling(ma_n).mean().shift(1)
    std = close.rolling(ma_n).std().shift(1)

    lower_entry = ma - k_entrada * std
    lower_stop = ma - k_stop * std

    bar_range = (high - low).replace(0.0, np.nan)
    # Posición relativa del cierre dentro del rango de su propia barra
    # (0 = cerró en el mínimo, 1 = cerró en el máximo). Usa solo datos
    # de la barra actual, ninguno futuro.
    close_pos = (close - low) / bar_range

    return pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "lower_entry": lower_entry,
            "lower_stop": lower_stop,
            "close_pos": close_pos,
        },
        index=df.index,
    )


def generate_signals(df, ma_n, k_entrada, k_stop, max_hold, frac_min):
    ind = indicators(df, ma_n, k_entrada, k_stop, max_hold, frac_min)

    close_vals = df["close"].values
    ma_vals = ind["ma"].values
    lower_entry_vals = ind["lower_entry"].values
    lower_stop_vals = ind["lower_stop"].values
    close_pos_vals = ind["close_pos"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de entrada: cierre por debajo de la banda inferior y
    # sin señales de caída libre dentro de la propia barra.
    entry_cond = (close_vals < lower_entry_vals) & (close_pos_vals > frac_min)

    in_position = False
    bars_held = 0

    for i in range(n):
        ma_i = ma_vals[i]

        if not in_position:
            if (not np.isnan(ma_i)) and (not np.isnan(close_pos_vals[i])) and entry_cond[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1

            if not np.isnan(ma_i):
                revert_to_mean = close_vals[i] > ma_i
                stop_hit = close_vals[i] < lower_stop_vals[i]
            else:
                revert_to_mean = False
                stop_hit = False

            time_out = bars_held >= max_hold

            if revert_to_mean or stop_hit or time_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits