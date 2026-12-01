import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_win": (20, 200, "int"),      # ventana para la beta rodante (regresion log_sp500 ~ log_gdaxi)
    "lookback": (20, 200, "int"),      # ventana para media/desviacion del spread (z-score)
    "z_entry": (1.0, 3.0, "float"),    # umbral de entrada en desviaciones estandar
    "z_exit": (0.0, 1.5, "float"),     # umbral de salida por reversion a la media
    "hold_max": (5, 60, "int"),        # barras 4h maximas en posicion (horizonte multisesion)
}


def indicators(df_a, df_b, beta_win, lookback, z_entry, z_exit, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Beta rodante de A sobre B (cov/var), estimada SOLO con barras pasadas:
    # se calcula sobre la ventana que termina en t y se desplaza una barra,
    # de modo que el valor usado en t proviene de datos hasta t-1.
    cov_ab = log_a.rolling(beta_win).cov(log_b)
    var_b = log_b.rolling(beta_win).var()
    beta = (cov_ab / var_b).shift(1)

    # Residuo log del spread cruzado (sp500 vs gdaxi ponderado por beta)
    spread = log_a - beta * log_b

    # Media y desviacion del residuo, usando solo historia pasada (shift 1)
    mean_lb = spread.rolling(lookback).mean().shift(1)
    std_lb = spread.rolling(lookback).std().shift(1)

    z = pd.Series(np.where(std_lb > 0, (spread - mean_lb) / std_lb, np.nan),
                  index=spread.index)

    out = pd.DataFrame({
        "log_a": log_a,
        "log_b": log_b,
        "beta": beta,
        "spread": spread,
        "mean": mean_lb,
        "std": std_lb,
        "z": z,
    })
    return out


def generate_signals(df_a, df_b, beta_win, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, beta_win, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0     # 0 = plano, 1 = largo spread (A caro/barato -> compra A vende B), -1 = corto spread
    bars_held = 0
    prev_z = np.nan

    z_vals = z.to_numpy()

    for i in range(n):
        zt = z_vals[i]

        if np.isnan(zt) or np.isnan(prev_z):
            prev_z = zt
            continue

        if position == 0:
            if zt < -z_entry and prev_z >= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif zt > z_entry and prev_z <= z_entry:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zt) < z_exit or bars_held >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zt) < z_exit or bars_held >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_held = 0

        prev_z = zt

    return entries_long, exits_long, entries_short, exits_short