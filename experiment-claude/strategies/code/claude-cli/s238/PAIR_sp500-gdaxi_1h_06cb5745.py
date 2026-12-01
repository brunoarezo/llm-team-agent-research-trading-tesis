import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (3, 20, "int"),
    "sd_min": (0.3, 1.5, "float"),
}


def _common_index(df_a, df_b):
    return df_a.index.intersection(df_b.index)


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, sd_min):
    idx = _common_index(df_a, df_b)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = ratio.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (ratio - media) / desv

    # mediana histórica previa de la propia desviación (estrictamente pasada)
    desv_mediana_hist = desv.expanding(min_periods=ventana).median().shift(1)

    filtro_dispersion = desv > (sd_min * desv_mediana_hist)

    # hora de cierre de cada barra (para la ventana horaria de la sesión americana)
    hora_cierre = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(
        {
            "ratio": ratio,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_mediana_hist": desv_mediana_hist,
            "filtro_dispersion": filtro_dispersion,
            "hora_cierre": hora_cierre,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, sd_min):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, sd_min)
    idx = ind.index

    z = ind["z"]
    filtro = ind["filtro_dispersion"].fillna(False)

    # Ventana horaria de la sesión americana con la sesión de contado europea ya cerrada.
    # Tramo amplio de varias horas de la tarde/noche americana (hora de cierre de barra, UTC asumido en el índice).
    hora_ini = 15
    ventana_h = 5
    hora_fin = hora_ini + ventana_h  # 20

    hora_cierre = ind["hora_cierre"]
    en_ventana = (hora_cierre >= hora_ini) & (hora_cierre <= hora_fin)
    fuera_ventana_cierre_forzado = hora_cierre > (hora_fin + 1)

    validos = z.notna() & filtro

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    cond_entrada_largo = validos & en_ventana & (z < -umbral_z)
    cond_entrada_corto = validos & en_ventana & (z > umbral_z)

    # Simulación secuencial de estado para aplicar salidas por |z|<umbral_salida,
    # hold_max barras, o fin de ventana horaria del día.
    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    cond_l = cond_entrada_largo.values
    cond_c = cond_entrada_corto.values
    fuera_forzado = fuera_ventana_cierre_forzado.values
    valid_arr = validos.values

    out_entradas_largo = np.zeros(len(idx), dtype=bool)
    out_entradas_corto = np.zeros(len(idx), dtype=bool)
    out_salidas_largo = np.zeros(len(idx), dtype=bool)
    out_salidas_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        zi = z_vals[i]
        vi = valid_arr[i]

        if posicion != 0:
            barras_en_pos += 1
            salir = False
            if vi and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif fuera_forzado[i]:
                salir = True

            if salir:
                if posicion == 1:
                    out_salidas_largo[i] = True
                else:
                    out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0
                continue

        if posicion == 0:
            if cond_l[i] and not cond_c[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_c[i] and not cond_l[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto