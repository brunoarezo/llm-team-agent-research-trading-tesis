import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            if position != 0:
                bars_in_pos += 1
            continue

        z_prev = z_vals[i - 1] if i > 0 else np.nan

        if position == 0:
            # Cruce hacia abajo de -entry_z: spread barato -> largo spread
            cruzo_abajo = (
                not np.isnan(z_prev) and z_prev >= -entry_z and zi < -entry_z
            )
            # Cruce hacia arriba de +entry_z: spread caro -> corto spread
            cruzo_arriba = (
                not np.isnan(z_prev) and z_prev <= entry_z and zi > entry_z
            )

            if cruzo_abajo and not cruzo_arriba:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif cruzo_arriba and not cruzo_abajo:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = False

            if abs(zi) <= exit_z:
                salir = True
            elif bars_in_pos >= hold_max:
                salir = True
            elif position == 1 and zi < -stop_z:
                salir = True
            elif position == -1 and zi > stop_z:
                salir = True

            if salir:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto