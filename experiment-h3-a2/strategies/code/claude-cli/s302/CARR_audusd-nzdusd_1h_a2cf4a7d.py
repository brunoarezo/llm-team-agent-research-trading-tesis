import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapido": (5, 30, "int"),
    "n_lento": (20, 100, "int"),
    "umbral_ret": (1.0, 3.0, "float"),
    "hold_max": (20, 200, "int"),
}


def _prep(df_a, df_b, n_rapido, n_lento):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    r = close_a / close_b

    media_rapida = r.rolling(n_rapido).mean().shift(1)
    media_lenta = r.rolling(n_lento).mean().shift(1)
    media_larga = r.rolling(4 * n_lento).mean().shift(1)

    ret_r = r.pct_change()
    std_ret = ret_r.rolling(n_lento).std().shift(1)

    return r, media_rapida, media_lenta, media_larga, std_ret


def indicators(df_a, df_b, n_rapido, n_lento, umbral_ret, hold_max):
    r, media_rapida, media_lenta, media_larga, std_ret = _prep(
        df_a, df_b, n_rapido, n_lento
    )

    desviacion = (r - media_rapida) / (r * std_ret.replace(0, np.nan))

    out = pd.DataFrame(
        {
            "r": r,
            "media_rapida": media_rapida,
            "media_lenta": media_lenta,
            "media_larga": media_larga,
            "std_ret": std_ret,
            "desviacion": desviacion,
            "deriva_alcista": media_lenta > media_larga,
            "deriva_bajista": media_lenta < media_larga,
        },
        index=r.index,
    )
    return out


def generate_signals(df_a, df_b, n_rapido, n_lento, umbral_ret, hold_max):
    r, media_rapida, media_lenta, media_larga, std_ret = _prep(
        df_a, df_b, n_rapido, n_lento
    )

    desviacion = (r - media_rapida) / (r * std_ret.replace(0, np.nan))

    deriva_alcista = media_lenta > media_larga
    deriva_bajista = media_lenta < media_larga

    valido = (
        media_rapida.notna()
        & media_lenta.notna()
        & media_larga.notna()
        & std_ret.notna()
        & (std_ret > 0)
    )

    entradas_largo = valido & deriva_alcista & (desviacion <= -umbral_ret)
    entradas_corto = valido & deriva_bajista & (desviacion >= umbral_ret)

    # exclusividad por seguridad (no deberían solaparse por construcción)
    solapado = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapado
    entradas_corto = entradas_corto & ~solapado

    n = len(r)
    salidas_largo = pd.Series(False, index=r.index)
    salidas_corto = pd.Series(False, index=r.index)

    r_vals = r.values
    media_rapida_vals = media_rapida.values
    deriva_alcista_vals = deriva_alcista.values
    deriva_bajista_vals = deriva_bajista.values
    entradas_largo_vals = entradas_largo.values
    entradas_corto_vals = entradas_corto.values

    salidas_largo_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if pos == 1:
            barras_en_pos += 1
            cruce_salida = (not np.isnan(r_vals[i])) and (
                not np.isnan(media_rapida_vals[i])
            ) and (r_vals[i] >= media_rapida_vals[i])
            corte_deriva = bool(deriva_bajista_vals[i])
            tiempo = barras_en_pos >= hold_max
            if cruce_salida or corte_deriva or tiempo:
                salidas_largo_vals[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            cruce_salida = (not np.isnan(r_vals[i])) and (
                not np.isnan(media_rapida_vals[i])
            ) and (r_vals[i] <= media_rapida_vals[i])
            corte_deriva = bool(deriva_alcista_vals[i])
            tiempo = barras_en_pos >= hold_max
            if cruce_salida or corte_deriva or tiempo:
                salidas_corto_vals[i] = True
                pos = 0
                barras_en_pos = 0

        if pos == 0:
            if entradas_largo_vals[i]:
                pos = 1
                barras_en_pos = 0
            elif entradas_corto_vals[i]:
                pos = -1
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=r.index)
    salidas_corto = pd.Series(salidas_corto_vals, index=r.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto