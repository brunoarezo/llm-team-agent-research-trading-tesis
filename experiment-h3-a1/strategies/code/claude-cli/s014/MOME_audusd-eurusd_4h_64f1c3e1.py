import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # nº de barras 4h para medir el retorno del spread
    "ventana_std": (50, 400, "int"),    # ventana para la desviación típica de normalización
    "umbral_z": (1.0, 3.0, "float"),    # umbral en desviaciones típicas para entrar
    "max_hold": (5, 60, "int"),         # nº máximo de barras en posición
}


def indicators(df_a, df_b, ventana, ventana_std, umbral_z, max_hold):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # Spread en log, sin usar información futura
    log_spread = np.log(close_a) - np.log(close_b)

    # Retorno del spread sobre 'ventana' barras cerradas (shift positivo => solo pasado)
    spread_change = log_spread - log_spread.shift(ventana)

    # Desviación típica móvil (solo datos pasados dentro de la ventana)
    rolling_std = spread_change.rolling(window=ventana_std, min_periods=ventana_std).std()
    rolling_std_safe = rolling_std.replace(0.0, np.nan)

    # Z-score del momentum del spread
    z = spread_change / rolling_std_safe

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["spread_change"] = spread_change
    out["rolling_std"] = rolling_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, ventana_std, umbral_z, max_hold):
    ind = indicators(df_a, df_b, ventana, ventana_std, umbral_z, max_hold)
    z_vals = ind["z"].to_numpy()

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0   # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        # --- Evaluar salida de la posición abierta ANTES de considerar una entrada nueva ---
        if position == 1:
            bars_held += 1
            if zi <= 0.0 or bars_held >= max_hold:
                exits_long.iat[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if zi >= 0.0 or bars_held >= max_hold:
                exits_short.iat[i] = True
                position = 0
                bars_held = 0

        # --- Si tras la salida (o si ya estaba plano) hay hueco, evaluar entrada ---
        # Al exigir umbral_z > 0, cruzar el umbral contrario implica haber cruzado ya
        # el cero: la salida de la dirección abierta y la entrada contraria quedan
        # garantizadas en la MISMA barra, sin retraso, resolviendo el giro directo.
        if position == 0:
            if zi > umbral_z:
                entries_long.iat[i] = True
                position = 1
                bars_held = 0
            elif zi < -umbral_z:
                entries_short.iat[i] = True
                position = -1
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short