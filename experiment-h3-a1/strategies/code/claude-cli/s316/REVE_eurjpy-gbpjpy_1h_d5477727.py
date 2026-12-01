import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "max_barras": (4, 48, "int"),
    "hora_fin": (12, 20, "int"),
}

_HORA_INICIO = 7  # apertura de Londres en UTC, fijo por razón económica (no es un parámetro libre)


def _spread_y_zscore(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.reindex(idx)
    close_b = close_b.reindex(idx)

    r = np.log(close_a) - np.log(close_b)
    r = pd.Series(r.to_numpy(copy=True), index=idx, name="r")

    media = r.rolling(window=ventana, min_periods=ventana).mean().shift(1)
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0).shift(1)

    z = (r - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, r, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, hora_fin):
    idx, r, media, desv, z = _spread_y_zscore(df_a, df_b, ventana)

    hora = pd.Series(idx.hour, index=idx)
    en_ventana = (hora >= _HORA_INICIO) & (hora <= hora_fin)

    out = pd.DataFrame(index=idx)
    out["spread_log"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["zscore"] = z
    out["en_ventana_liquidez"] = en_ventana.astype(bool)
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras, hora_fin):
    idx, r, media, desv, z = _spread_y_zscore(df_a, df_b, ventana)
    n = len(idx)

    hora = idx.hour.to_numpy(copy=True)
    dow = idx.dayofweek.to_numpy(copy=True)
    en_ventana = (hora >= _HORA_INICIO) & (hora <= hora_fin)

    z_arr = z.to_numpy(copy=True)
    valido = ~np.isnan(z_arr)

    # cierre forzado: última barra dentro de la ventana de liquidez del viernes
    es_viernes = dow == 4
    es_viernes_en_ventana = es_viernes & en_ventana
    cierre_forzado = np.zeros(n, dtype=bool)
    for i in range(n):
        if es_viernes_en_ventana[i]:
            es_ultima = (i == n - 1) or (not es_viernes_en_ventana[i + 1])
            if es_ultima:
                cierre_forzado[i] = True

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z_arr[i]
        tiene_z = valido[i]
        ventana_ok = en_ventana[i]

        if posicion == 0:
            if tiene_z and ventana_ok:
                if z_i < -umbral_entrada:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z_i > umbral_entrada:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir = cierre_forzado[i] or (barras_en_pos >= max_barras) or \
                (tiene_z and abs(z_i) < umbral_salida)
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = cierre_forzado[i] or (barras_en_pos >= max_barras) or \
                (tiene_z and abs(z_i) < umbral_salida)
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto