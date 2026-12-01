import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (12, 72, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_estabilidad": (200, 1000, "int"),
    "umbral_estabilidad": (0.5, 0.95, "float"),
    "m_salida": (12, 72, "int"),
}

_BANDA_VIVA = 2.0
_STOP_Z = 3.0


def indicators(df_a, df_b, ventana, umbral_z, ventana_estabilidad, umbral_estabilidad, m_salida):
    idx = df_a.index

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    sigma = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    sigma_seguro = sigma.replace(0.0, np.nan)
    z = (spread - media) / sigma_seguro

    dentro_banda = (z.abs() < _BANDA_VIVA).astype(float)
    frac_estable = dentro_banda.rolling(ventana_estabilidad, min_periods=ventana_estabilidad).mean()

    hora = pd.Series(idx.hour, index=idx)
    en_sesion = ((hora >= 22) | (hora < 7)).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "frac_estable": frac_estable,
            "en_sesion": en_sesion,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_estabilidad, umbral_estabilidad, m_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, ventana_estabilidad, umbral_estabilidad, m_salida)

    idx = df_a.index
    n = len(idx)

    z = ind["z"].values
    frac = ind["frac_estable"].values
    en_sesion = ind["en_sesion"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        fi = frac[i]
        si = en_sesion[i]
        valido = not np.isnan(zi) and not np.isnan(fi)

        if posicion == 0:
            if valido and si >= 0.5 and fi >= umbral_estabilidad:
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if posicion == 1:
                if valido and (zi >= 0.0 or zi <= -_STOP_Z):
                    salir = True
                if barras_en_pos >= m_salida:
                    salir = True
                if salir:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_pos = 0
            else:
                if valido and (zi <= 0.0 or zi >= _STOP_Z):
                    salir = True
                if barras_en_pos >= m_salida:
                    salir = True
                if salir:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto