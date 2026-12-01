import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (4, 40, "int"),
}


def _en_sesion(indice):
    # Sesion de contado EE. UU.: 09:30 - 16:00, usando solo la hora de la
    # propia barra (no requiere ninguna barra futura).
    horas = indice.time
    inicio = pd.Timestamp("09:30").time()
    fin = pd.Timestamp("16:00").time()
    return (horas >= inicio) & (horas < fin)


def _cerca_del_cierre(indice):
    # Ultimo tramo de la sesion: fuerza el cierre de posiciones abiertas
    # antes de que termine el contado. Depende solo de la hora de la barra
    # actual.
    horas = indice.time
    limite = pd.Timestamp("15:45").time()
    return horas >= limite


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z = (spread - media) / desviacion_segura

    en_sesion = pd.Series(_en_sesion(spread.index), index=spread.index)
    cerca_cierre = pd.Series(_cerca_del_cierre(spread.index), index=spread.index)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "en_sesion": en_sesion,
            "cerca_cierre": cerca_cierre,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"].values
    en_sesion = ind["en_sesion"].values
    cerca_cierre = ind["cerca_cierre"].values
    n = len(z)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if z_valido and en_sesion[i] and not cerca_cierre[i]:
                if zi < -umbral_entrada:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            forzar_salida = (
                cerca_cierre[i] or (not en_sesion[i]) or (barras_en_posicion >= hold_max)
            )

            if posicion == 1:
                cruce_a_cero = z_valido and zi >= -umbral_salida
                if forzar_salida or cruce_a_cero:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                cruce_a_cero = z_valido and zi <= umbral_salida
                if forzar_salida or cruce_a_cero:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto