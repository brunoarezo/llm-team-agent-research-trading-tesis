import numpy as np
import pandas as pd

# Sesión de Tokio en horas UTC (aprox. 00:00-09:00 UTC = 09:00-18:00 JST).
# Es una constante estructural del filtro (no un parámetro libre) porque su
# justificación es el horario real de la sesión, no un valor a optimizar.
TOKYO_START_HOUR = 0
TOKYO_END_HOUR = 9

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.05, 0.6, "float"),
    "hold_max": (5, 50, "int"),
    "stop_z": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, stop_z):
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Residuo eurjpy - gbpjpy: aproximación de eurgbp pero expresado sobre
    # dos pares yen de mayor volatilidad.
    residual = log_a - log_b

    roll_mean = residual.rolling(window=ventana, min_periods=ventana).mean()
    roll_std = residual.rolling(window=ventana, min_periods=ventana).std()

    z = (residual - roll_mean) / roll_std.replace(0.0, np.nan)

    hour = pd.Series(idx.hour, index=idx)
    fuera_tokio = ~((hour >= TOKYO_START_HOUR) & (hour < TOKYO_END_HOUR))

    out = pd.DataFrame(
        {
            "residual": residual,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z": z,
            "hour": hour,
            "fuera_tokio": fuera_tokio,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, stop_z):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, stop_z)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].values
    fuera_tokio_vals = ind["fuera_tokio"].values

    position = 0  # 0 = plano, 1 = largo spread (comprar A, vender B), -1 = corto spread
    entry_idx = -1

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if fuera_tokio_vals[i]:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    position = 1
                    entry_idx = i
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    position = -1
                    entry_idx = i

        elif position == 1:
            hold = i - entry_idx
            reversion = abs(zi) < exit_z
            tiempo_max = hold >= hold_max
            stop = zi < -stop_z
            if reversion or tiempo_max or stop:
                salidas_largo.iloc[i] = True
                position = 0
                entry_idx = -1

        elif position == -1:
            hold = i - entry_idx
            reversion = abs(zi) < exit_z
            tiempo_max = hold >= hold_max
            stop = zi > stop_z
            if reversion or tiempo_max or stop:
                salidas_corto.iloc[i] = True
                position = 0
                entry_idx = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto