import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 150, "int"),
    "min_desv": (0.001, 0.02, "float"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_desv):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    desv_valida = desv > min_desv
    desv_segura = desv.where(desv_valida)

    z = (spread - media) / desv_segura

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_valida"] = desv_valida
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_desv):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, min_desv)
    z = ind["z"]
    desv_valida = ind["desv_valida"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid_vals = desv_valida.to_numpy()

    z_extremo = z_entrada + 2.0

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = bool(valid_vals[i]) if not pd.isna(valid_vals[i]) else False
        zi_ok = not pd.isna(zi)

        if posicion == 0:
            if zi_ok and valido:
                if zi < -z_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > z_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if zi_ok:
                if abs(zi) < z_salida:
                    salir = True
                elif abs(zi) > z_extremo:
                    salir = True
            if not salir and barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto