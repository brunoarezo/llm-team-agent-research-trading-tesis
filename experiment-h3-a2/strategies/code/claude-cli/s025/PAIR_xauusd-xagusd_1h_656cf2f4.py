import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_bars": (12, 72, "int"),
    "umbral_stop": (3.0, 6.0, "float"),
}


def _z_score(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.ewm(span=ventana, adjust=False, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desviacion.replace(0.0, np.nan)
    return spread, media, desviacion, z


def _sesion_valida(index):
    horas = index.hour
    return (horas >= 8) & (horas < 21)


def _fin_ventana_entrada(index):
    horas = index.hour
    return horas >= 19


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_bars, umbral_stop):
    spread, media, desviacion, z = _z_score(df_a, df_b, ventana)
    sesion = _sesion_valida(df_a.index)
    ventana_entrada_abierta = sesion & (~_fin_ventana_entrada(df_a.index))

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desviacion_spread"] = desviacion
    out["z_score"] = z
    out["en_sesion"] = sesion
    out["ventana_entrada_abierta"] = ventana_entrada_abierta
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_bars, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_bars, umbral_stop)
    z = ind["z_score"]
    ventana_entrada_abierta = ind["ventana_entrada_abierta"]
    en_sesion = ind["en_sesion"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    z_vals = z.to_numpy()
    entrada_ok = ventana_entrada_abierta.to_numpy()
    sesion_ok = en_sesion.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion != 0:
            barras_en_pos += 1
            debe_salir = False
            if valido:
                if abs(zi) < umbral_salida:
                    debe_salir = True
                elif abs(zi) > umbral_stop:
                    debe_salir = True
            if barras_en_pos >= max_bars:
                debe_salir = True
            # Forzar salida si se sale del rango horario válido (evita quedar
            # atrapado fuera de la sesión sin gestión, aunque puede mantenerse
            # overnight dentro del ciclo de max_bars según la idea).
            if debe_salir:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0
            continue

        if valido and entrada_ok[i] and sesion_ok[i]:
            if zi < -umbral_entrada:
                ent_l[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_entrada:
                ent_c[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=z.index)
    salidas_largo = pd.Series(sal_l, index=z.index)
    entradas_corto = pd.Series(ent_c, index=z.index)
    salidas_corto = pd.Series(sal_c, index=z.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto