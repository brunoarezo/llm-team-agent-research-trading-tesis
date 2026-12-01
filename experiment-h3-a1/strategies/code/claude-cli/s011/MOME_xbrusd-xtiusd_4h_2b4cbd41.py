import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "lookback": (200, 500, "int"),          # barras de 4h para el momentum de 60 dias (~360)
    "theta": (0.005, 0.04, "float"),        # umbral de diferencia de rendimiento log a 60 dias
    "exit_frac": (0.2, 0.8, "float"),       # fraccion de theta para el umbral de salida por agotamiento
    "dislocation_window": (100, 400, "int"),# ventana para media/desv. del ratio log(Brent/WTI)
    "dislocation_z": (2.0, 6.0, "float"),   # z-score del ratio a partir del cual se fuerza el cierre
}


def indicators(df_a, df_b, lookback, theta, exit_frac, dislocation_window, dislocation_z):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Momentum de medio plazo (60 dias de negociacion) por instrumento
    r_a = log_a - log_a.shift(lookback)
    r_b = log_b - log_b.shift(lookback)

    # Fuerza relativa Brent vs WTI
    d = r_a - r_b

    # Ratio log del spread para detectar dislocacion estructural
    ratio = log_a - log_b
    ratio_mean = ratio.rolling(dislocation_window, min_periods=dislocation_window).mean()
    ratio_std = ratio.rolling(dislocation_window, min_periods=dislocation_window).std()
    ratio_z = (ratio - ratio_mean) / ratio_std.where(ratio_std > 0)

    # Muestreo semanal: solo la ultima barra de negociacion de cada viernes.
    # Se usa unicamente la estructura horaria fija de la propia barra (nunca datos futuros):
    # la hora maxima observada en el indice representa el cierre de sesion del dia.
    idx = df_a.index
    last_hour_of_day = idx.hour.max()
    is_week_sample = pd.Series(
        (idx.dayofweek == 4) & (idx.hour == last_hour_of_day),
        index=idx,
    )

    exit_theta = theta * exit_frac

    out = pd.DataFrame(index=idx)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["ratio"] = ratio
    out["ratio_mean"] = ratio_mean
    out["ratio_std"] = ratio_std
    out["ratio_z"] = ratio_z
    out["exit_theta"] = exit_theta
    out["is_week_sample"] = is_week_sample
    return out


def generate_signals(df_a, df_b, lookback, theta, exit_frac, dislocation_window, dislocation_z):
    ind = indicators(df_a, df_b, lookback, theta, exit_frac, dislocation_window, dislocation_z)

    idx = df_a.index
    n = len(idx)

    d_vals = ind["d"].to_numpy()
    z_vals = ind["ratio_z"].to_numpy()
    sample_vals = ind["is_week_sample"].to_numpy()
    exit_theta = theta * exit_frac

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (Brent-WTI), -1 = corto spread

    for i in range(n):
        if not sample_vals[i]:
            continue

        di = d_vals[i]
        if math.isnan(di):
            continue

        zi = z_vals[i]
        forced_exit = (not math.isnan(zi)) and (abs(zi) > dislocation_z)

        if position == 0:
            if forced_exit:
                continue
            if di > theta:
                long_entry[i] = True
                position = 1
            elif di < -theta:
                short_entry[i] = True
                position = -1

        elif position == 1:
            if forced_exit:
                long_exit[i] = True
                position = 0
            elif di < -theta:
                # la fuerza relativa se invierte: cerrar largo y abrir corto en la misma barra
                long_exit[i] = True
                short_entry[i] = True
                position = -1
            elif abs(di) < exit_theta:
                long_exit[i] = True
                position = 0

        elif position == -1:
            if forced_exit:
                short_exit[i] = True
                position = 0
            elif di > theta:
                short_exit[i] = True
                long_entry[i] = True
                position = 1
            elif abs(di) < exit_theta:
                short_exit[i] = True
                position = 0

    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto