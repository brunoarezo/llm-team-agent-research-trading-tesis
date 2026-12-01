import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_ini": (0, 6, "int"),
    "n_ref": (10, 60, "int"),
    "k_desv": (0.5, 3.0, "float"),
    "hora_salida": (6, 12, "int"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, ventana_ini, n_ref, k_desv, hora_salida, hold_max):
    close = df["close"]
    ret = close.pct_change()

    media_ref = close.rolling(n_ref, min_periods=n_ref).mean()
    desv_ref = ret.rolling(n_ref, min_periods=n_ref).std()

    # proxy de "tics" por barra: usamos volumen (número de operaciones/tics)
    vol = df["volume"]
    mediana_vol = vol.rolling(n_ref, min_periods=n_ref).median()

    umbral_inferior = media_ref - k_desv * desv_ref

    hora = df.index.hour
    ventana_fin = (ventana_ini + 2) % 24
    if ventana_ini <= ventana_fin:
        en_ventana = (hora >= ventana_ini) & (hora <= ventana_fin)
    else:
        en_ventana = (hora >= ventana_ini) | (hora <= ventana_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    en_horario_salida = pd.Series(hora >= hora_salida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["media_ref"] = media_ref
    out["desv_ref"] = desv_ref
    out["umbral_inferior"] = umbral_inferior
    out["mediana_vol"] = mediana_vol
    out["en_ventana"] = en_ventana.astype(float)
    out["en_horario_salida"] = en_horario_salida.astype(float)

    return out


def generate_signals(df, ventana_ini, n_ref, k_desv, hora_salida, hold_max):
    ind = indicators(df, ventana_ini, n_ref, k_desv, hora_salida, hold_max)
    close = df["close"]
    vol = df["volume"]

    cond_precio = close < ind["umbral_inferior"]
    cond_vol = vol < ind["mediana_vol"]
    cond_ventana = ind["en_ventana"] > 0.5

    entradas = cond_precio & cond_vol & cond_ventana
    entradas = entradas.fillna(False)

    vuelta_media = close > ind["media_ref"]
    salida_hora = ind["en_horario_salida"] > 0.5

    n = len(df)
    entradas_arr = entradas.to_numpy()
    vuelta_media_arr = vuelta_media.fillna(False).to_numpy()
    salida_hora_arr = salida_hora.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            condicion_salida = vuelta_media_arr[i] or salida_hora_arr[i] or (barras_en_pos >= hold_max)
            if condicion_salida:
                salidas_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
            continue

        if entradas_arr[i]:
            en_posicion = True
            barras_en_pos = 0

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas