import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread_and_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def _sesion_overlap(index):
    # Sesión de solapamiento aproximada entre LSE (08:00-16:30 Londres) y
    # XETRA (08:00-16:30 Fráncfort/CET): ambas abiertas en horario UTC
    # entre 08:00 y 15:30 (última hora antes del cierre de Londres bajo
    # CET/CEST, considerando el desfase horario habitual entre ambas
    # zonas). Se usa la hora UTC del índice de las barras.
    horas = index.hour
    return (horas >= 8) & (horas <= 14)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, desv, z = _spread_and_zscore(df_a, df_b, ventana)
    en_sesion = _sesion_overlap(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_movil"] = media
    out["desv_tipica"] = desv
    out["zscore"] = z
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["zscore"]
    en_sesion = ind["en_sesion"]

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and sesion_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto