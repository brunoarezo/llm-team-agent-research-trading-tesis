import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "umbral_z": (1.2, 3.5, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "barras_max": (20, 250, "int"),
}


def _zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    idx = log_a.index.intersection(log_b.index)
    log_a = log_a.loc[idx]
    log_b = log_b.loc[idx]

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media_larga"] = media
    out["desv_larga"] = desv
    out["z"] = z
    out["umbral_z"] = umbral_z
    out["umbral_salida"] = umbral_salida
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, barras_max):
    _, _, _, z = _zscore(df_a, df_b, ventana)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    # Bandera para exigir cruce del umbral "desde dentro" antes de poder reentrar
    fuera_banda_prev = False
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            fuera_banda_prev = False
            continue

        dentro_banda_entrada = abs(zi) < umbral_z
        fuera_banda_entrada = abs(zi) >= umbral_z

        if estado == 0:
            # Solo permitir entrada si el cruce viene desde dentro de la banda
            if fuera_banda_entrada and not fuera_banda_prev:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_posicion = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            vuelta_banda = abs(zi) < umbral_salida
            salida_tiempo = barras_en_posicion >= barras_max

            if estado == 1 and (vuelta_banda or salida_tiempo):
                salidas_largo.iloc[i] = True
                estado = 0
            elif estado == -1 and (vuelta_banda or salida_tiempo):
                salidas_corto.iloc[i] = True
                estado = 0

        fuera_banda_prev = fuera_banda_entrada

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto