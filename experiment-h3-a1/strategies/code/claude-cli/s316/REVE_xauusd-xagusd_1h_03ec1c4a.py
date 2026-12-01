import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (5, 60, "int"),
    "hora_fin": (12, 21, "int"),
}

HORA_INI = 12  # inicio ventana de liquidez UTC (solape Londres-NY / fixings)


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, hora_fin):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    r = np.log(close_a) - np.log(close_b)

    media = r.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = r.rolling(window=ventana, min_periods=ventana).std().shift(1)

    z = (r - media) / desv

    hora = pd.Series(idx.hour, index=idx)
    dia_semana = pd.Series(idx.dayofweek, index=idx)

    en_ventana = (hora >= HORA_INI) & (hora <= hora_fin)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["en_ventana"] = en_ventana
    out["hora"] = hora
    out["dia_semana"] = dia_semana

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, hora_fin):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, hora_fin)

    idx = ind.index
    z = ind["z"]
    en_ventana = ind["en_ventana"]
    hora = ind["hora"]
    dia_semana = ind["dia_semana"]

    valid = z.notna()

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # Cierre forzoso: última barra de la ventana de liquidez del viernes
    es_viernes = dia_semana == 4
    ultima_barra_viernes = es_viernes & en_ventana & (hora == hora_fin)

    pos = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        z_i = z.iloc[i]
        ok = bool(valid.iloc[i]) and bool(en_ventana.iloc[i])
        forzar_cierre = bool(ultima_barra_viernes.iloc[i])

        if pos == 0:
            if ok and z_i < -umbral_entrada:
                entradas_largo.iloc[i] = True
                pos = 1
                barras_en_pos = 0
            elif ok and z_i > umbral_entrada:
                entradas_corto.iloc[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            salir = forzar_cierre or barras_en_pos >= max_barras
            if not salir and pd.notna(z_i) and abs(z_i) < umbral_salida:
                salir = True
            if salir:
                salidas_largo.iloc[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            salir = forzar_cierre or barras_en_pos >= max_barras
            if not salir and pd.notna(z_i) and abs(z_i) < umbral_salida:
                salir = True
            if salir:
                salidas_corto.iloc[i] = True
                pos = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto