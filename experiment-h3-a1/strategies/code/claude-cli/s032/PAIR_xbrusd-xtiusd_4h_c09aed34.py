import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (150, 700, "int"),
    "umbral_z": (1.2, 3.5, "float"),
    "salida_z": (0.1, 0.8, "float"),
    "min_desv_abs": (0.3, 2.5, "float"),
    "max_barras": (20, 240, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    norm_a = close_a / close_a.iloc[0]
    norm_b = close_b / close_b.iloc[0]

    spread = norm_a - norm_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    return spread, media, desv, zscore


def indicators(df_a, df_b, ventana, umbral_z, salida_z, min_desv_abs, max_barras):
    spread, media, desv, zscore = _spread_zscore(df_a, df_b, ventana)

    dislocacion_abs = (spread - media).abs()
    dislocacion_en_desv = dislocacion_abs / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_larga"] = media
    out["desviacion_larga"] = desv
    out["zscore"] = zscore
    out["dislocacion_abs"] = dislocacion_abs
    out["dislocacion_en_desv"] = dislocacion_en_desv

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, min_desv_abs, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, min_desv_abs, max_barras)

    zscore = ind["zscore"]
    dislocacion_en_desv = ind["dislocacion_en_desv"]

    valido = zscore.notna() & dislocacion_en_desv.notna()

    condicion_barato = (zscore <= -umbral_z) & (dislocacion_en_desv >= min_desv_abs) & valido
    condicion_caro = (zscore >= umbral_z) & (dislocacion_en_desv >= min_desv_abs) & valido

    dentro_banda_salida = zscore.abs() <= salida_z

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_posicion = 0

    idx = df_a.index
    barato_arr = condicion_barato.to_numpy()
    caro_arr = condicion_caro.to_numpy()
    salida_arr = dentro_banda_salida.to_numpy()
    valido_arr = valido.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_arr[i]:
            continue

        if posicion == 1:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= max_barras:
                sl[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= max_barras:
                sc[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if barato_arr[i]:
                el[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_arr[i]:
                ec[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto