import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (10, 150, "int"),
}


def _spread(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    ret_a = log_a.diff()
    # usdcad invertido: -1 para alinear como "largo del bloque materia prima"
    ret_b = -log_b.diff()

    acum_a = ret_a.rolling(ventana, min_periods=ventana).sum()
    acum_b = ret_b.rolling(ventana, min_periods=ventana).sum()

    spread = acum_a - acum_b
    return spread


def indicators(df_a, df_b, ventana, n_z, umbral_z, umbral_salida, max_barras):
    spread = _spread(df_a, df_b, ventana)

    media = spread.rolling(n_z, min_periods=n_z).mean().shift(1)
    desv = spread.rolling(n_z, min_periods=n_z).std().shift(1)

    z = (spread - media) / desv

    # filtro de exclusion de rupturas de regimen: desviacion actual (con
    # datos ya cerrados hasta la barra anterior) respecto a su percentil
    # alto reciente sobre la misma ventana n_z
    desv_shift = desv
    percentil_alto = desv_shift.rolling(n_z, min_periods=n_z).quantile(0.85)
    regimen_estable = desv_shift <= percentil_alto

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["percentil_alto_desv"] = percentil_alto
    out["regimen_estable"] = regimen_estable
    return out


def generate_signals(df_a, df_b, ventana, n_z, umbral_z, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, n_z, umbral_z, umbral_salida, max_barras)
    z = ind["z"]
    regimen_estable = ind["regimen_estable"].fillna(False)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    regimen_vals = regimen_estable.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        reg_i = regimen_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and reg_i and zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and reg_i and zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salida_z = valido and zi >= -umbral_salida
            salida_tiempo = barras_en_pos >= max_barras
            if salida_z or salida_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salida_z = valido and zi <= umbral_salida
            salida_tiempo = barras_en_pos >= max_barras
            if salida_z or salida_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto