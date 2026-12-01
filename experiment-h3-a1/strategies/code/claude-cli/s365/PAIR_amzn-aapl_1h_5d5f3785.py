import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ratio = (log_a - log_b).reindex(df_a.index)

    media = ratio.rolling(ventana).mean()
    desv = ratio.rolling(ventana).std()
    z = (ratio - media) / desv

    desv_mediana = desv.rolling(ventana * 4).median()
    dispersion_ok = desv > desv_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_mediana"] = desv_mediana
    out["dispersion_ok"] = dispersion_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"].fillna(False)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    disp_vals = dispersion_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if di and zi <= -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif di and zi >= umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_reversion = zi >= -umbral_salida
            salir_stop = zi <= -umbral_stop
            salir_tiempo = barras_en_pos >= hold_max
            if salir_reversion or salir_stop or salir_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_reversion = zi <= umbral_salida
            salir_stop = zi >= umbral_stop
            salir_tiempo = barras_en_pos >= hold_max
            if salir_reversion or salir_stop or salir_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto