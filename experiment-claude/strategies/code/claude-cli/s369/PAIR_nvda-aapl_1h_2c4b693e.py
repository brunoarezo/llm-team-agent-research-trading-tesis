import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_len": (50, 300, "int"),     # ventana larga de anclaje para el nivel "justo" del log-ratio
    "z_len": (5, 60, "int"),        # ventana corta para la volatilidad del z-score y el filtro de pata
    "z_in": (1.0, 3.5, "float"),    # umbral de entrada del z-score
    "z_exit": (0.1, 1.5, "float"),  # umbral de salida (reversión completada)
    "z_stop": (2.5, 6.0, "float"),  # umbral de stop (dislocación que no reverte)
}


def _common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, ma_len, z_len, z_in, z_exit, z_stop):
    a, b = _common(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    log_ratio = log_a - log_b

    mean_long = log_ratio.rolling(ma_len, min_periods=ma_len).mean()
    std_long = log_ratio.rolling(ma_len, min_periods=ma_len).std()

    mean_short = log_ratio.rolling(z_len, min_periods=z_len).mean()
    std_short = log_ratio.rolling(z_len, min_periods=z_len).std()

    # Nivel de anclaje LARGO (mean_long) normalizado por volatilidad CORTA (std_short):
    # evita que la deriva de la ratio dispare entradas, pero el disparo reacciona rápido.
    z = (log_ratio - mean_long) / std_short

    # Filtro "una pata": dislocación propia de cada activo (retorno normalizado por su
    # propia ventana corta), para exigir que el movimiento venga de un solo instrumento
    # y no de un corrimiento conjunto del par.
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    z_leg_a = (ret_a - ret_a.rolling(z_len, min_periods=z_len).mean()) / ret_a.rolling(z_len, min_periods=z_len).std()
    z_leg_b = (ret_b - ret_b.rolling(z_len, min_periods=z_len).mean()) / ret_b.rolling(z_len, min_periods=z_len).std()
    leg_dislocation = np.maximum(z_leg_a.abs(), z_leg_b.abs())

    out = pd.DataFrame(index=a.index)
    out["log_ratio"] = log_ratio
    out["mean_long"] = mean_long
    out["std_long"] = std_long
    out["mean_short"] = mean_short
    out["std_short"] = std_short
    out["z"] = z
    out["z_leg_a"] = z_leg_a
    out["z_leg_b"] = z_leg_b
    out["leg_dislocation"] = leg_dislocation
    return out


def generate_signals(df_a, df_b, ma_len, z_len, z_in, z_exit, z_stop):
    ind = indicators(df_a, df_b, ma_len, z_len, z_in, z_exit, z_stop)

    # Todo desplazado una barra: la decisión de la barra actual solo usa info ya cerrada.
    z = ind["z"].shift(1)
    leg = ind["leg_dislocation"].shift(1)

    idx = ind.index
    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    leg_thr = 0.5 * z_in
    z_vals = z.to_numpy()
    leg_vals = leg.to_numpy()

    state = 0  # 0 = plano, 1 = largo spread (compra A / vende B), -1 = corto spread
    for i in range(n):
        zi = z_vals[i]
        legi = leg_vals[i]
        if np.isnan(zi) or np.isnan(legi):
            continue

        if state == 0:
            if zi < -z_in and legi >= leg_thr:
                entries_long.iloc[i] = True
                state = 1
            elif zi > z_in and legi >= leg_thr:
                entries_short.iloc[i] = True
                state = -1
        elif state == 1:
            if zi > -z_exit or zi < -z_stop:
                exits_long.iloc[i] = True
                state = 0
        elif state == -1:
            if zi < z_exit or zi > z_stop:
                exits_short.iloc[i] = True
                state = 0

    return entries_long, exits_long, entries_short, exits_short