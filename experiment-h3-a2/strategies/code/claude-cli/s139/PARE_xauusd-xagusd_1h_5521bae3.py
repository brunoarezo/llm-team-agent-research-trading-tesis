import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "entry_z": (1.2, 3.2, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "vol_min": (0.0005, 0.01, "float"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_min, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    vol_ok = desv > vol_min

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, vol_min, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = vol_ok_vals[i] and not np.isnan(zi)

        if posicion == 0:
            if valido and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = (valido and abs(zi) < exit_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (valido and abs(zi) < exit_z) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto