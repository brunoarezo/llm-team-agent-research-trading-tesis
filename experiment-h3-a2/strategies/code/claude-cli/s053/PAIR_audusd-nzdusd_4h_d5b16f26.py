import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "max_hold": (6, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_hold)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_prev = z.shift(1)

    # Cruce hacia abajo por -entry_z: entrada largo (barato)
    cruce_entrada_largo = (z_prev >= -entry_z) & (z < -entry_z)
    # Cruce hacia arriba por +entry_z: entrada corto (caro)
    cruce_entrada_corto = (z_prev <= entry_z) & (z > entry_z)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    ent_largo_cross = cruce_entrada_largo.to_numpy()
    ent_corto_cross = cruce_entrada_corto.to_numpy()

    out_largo_entry = np.zeros(n, dtype=bool)
    out_largo_exit = np.zeros(n, dtype=bool)
    out_corto_entry = np.zeros(n, dtype=bool)
    out_corto_exit = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and ent_largo_cross[i]:
                position = 1
                bars_in_pos = 0
                out_largo_entry[i] = True
            elif valid and ent_corto_cross[i]:
                position = -1
                bars_in_pos = 0
                out_corto_entry[i] = True
        else:
            bars_in_pos += 1
            salir = False
            if valid:
                if abs(zi) < exit_z:
                    salir = True
                elif abs(zi) > stop_z:
                    salir = True
            if bars_in_pos >= max_hold:
                salir = True

            if salir:
                if position == 1:
                    out_largo_exit[i] = True
                else:
                    out_corto_exit[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(out_largo_entry, index=idx)
    salidas_largo = pd.Series(out_largo_exit, index=idx)
    entradas_corto = pd.Series(out_corto_entry, index=idx)
    salidas_corto = pd.Series(out_corto_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto