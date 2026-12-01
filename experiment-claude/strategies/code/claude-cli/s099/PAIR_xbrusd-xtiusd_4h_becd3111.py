import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "hold_max": (10, 300, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    # log-ratio de cierres (barras cerradas), su media/desviación móviles y el z-score
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["z"]
    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi < -entry_z:
                position = 1
                barras_en_pos = 0
                entradas_largo.iloc[i] = True
            elif zi > entry_z:
                position = -1
                barras_en_pos = 0
                entradas_corto.iloc[i] = True
        else:
            barras_en_pos += 1
            if position == 1:
                # sale cuando z cruza cero o el residuo se achica por debajo de exit_z
                salir = (zi >= -exit_z) or (barras_en_pos >= hold_max)
                if salir:
                    salidas_largo.iloc[i] = True
                    position = 0
                    barras_en_pos = 0
            else:
                salir = (zi <= exit_z) or (barras_en_pos >= hold_max)
                if salir:
                    salidas_corto.iloc[i] = True
                    position = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto