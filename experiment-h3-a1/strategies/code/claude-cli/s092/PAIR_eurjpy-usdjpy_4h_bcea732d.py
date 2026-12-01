import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "disp_n": (5, 40, "int"),
    "disp_mult": (1.0, 3.0, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, disp_n, disp_mult, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    desv = r.rolling(ventana, min_periods=ventana).std()
    z = (r - media) / desv

    disp_actual = r.rolling(disp_n, min_periods=disp_n).std()
    disp_mediana = disp_actual.rolling(ventana, min_periods=ventana).median()

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["disp_actual"] = disp_actual
    out["disp_mediana"] = disp_mediana
    out["disp_ok"] = disp_actual <= disp_mult * disp_mediana

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, disp_n, disp_mult, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_z, disp_n, disp_mult, max_hold)
    z = ind["z"]
    disp_ok = ind["disp_ok"].fillna(False)

    valid = z.notna()

    cond_largo = (z < -umbral_z) & disp_ok & valid
    cond_corto = (z > umbral_z) & disp_ok & valid

    z_sign = np.sign(z.fillna(0.0))
    cruce_cero = (z_sign != z_sign.shift(1)) & (z_sign.shift(1) != 0) & valid & valid.shift(1).fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    idx = z.index
    for i in range(n):
        salida_forzada = False
        cambio_signo = bool(cruce_cero.iloc[i])

        if posicion != 0:
            barras_en_pos += 1
            if cambio_signo or barras_en_pos >= max_hold:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
                salida_forzada = True

        if posicion == 0:
            if cond_largo.iloc[i] and not cond_corto.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto.iloc[i] and not cond_largo.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto