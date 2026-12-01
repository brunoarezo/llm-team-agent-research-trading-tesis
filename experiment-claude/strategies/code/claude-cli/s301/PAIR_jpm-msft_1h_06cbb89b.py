import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = log_a - log_b
    media = r.rolling(ventana, min_periods=ventana).mean()
    desviacion = r.rolling(ventana, min_periods=ventana).std()

    z = (r - media) / desviacion.replace(0.0, np.nan)

    # Marca de primera barra de la sesión (para excluir el gap overnight)
    session_day = pd.Series(r.index.date, index=r.index)
    es_primera_barra = session_day.ne(session_day.shift(1))
    es_primera_barra.iloc[0] = True

    out = pd.DataFrame(index=r.index)
    out["r"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["es_primera_barra"] = es_primera_barra

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)

    z = ind["z"]
    valido = z.notna() & (~ind["es_primera_barra"])

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    idx = z.index
    for i in range(len(idx)):
        zi = z.iloc[i]
        ok = bool(valido.iloc[i])

        if en_largo:
            barras_en_pos += 1
            salir = (not ok) or (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (not ok) or (abs(zi) < umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if ok and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif ok and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto