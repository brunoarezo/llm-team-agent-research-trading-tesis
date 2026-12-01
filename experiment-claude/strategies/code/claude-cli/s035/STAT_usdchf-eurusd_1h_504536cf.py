import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "ventana_vol": (100, 400, "int"),
    "umbral_entrada": (1.0, 3.5, "float"),
    "umbral_salida": (0.05, 1.0, "float"),
    "max_barras": (10, 80, "int"),
}


def _overlap_mask(index):
    # Ventana de solapamiento Londres-Nueva York, asumiendo índice en UTC.
    horas = pd.Series(index.hour, index=index)
    return horas.isin([13, 14, 15, 16])


def indicators(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, max_barras):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    cumret_a = ret_a.rolling(window=ventana, min_periods=ventana).sum()
    cumret_b = ret_b.rolling(window=ventana, min_periods=ventana).sum()

    # Residuo del bloque europeo: si usdchf y eurusd se mueven en sentidos
    # opuestos por construcción, la suma de sus retornos acumulados debe
    # oscilar en torno a cero.
    spread = cumret_a + cumret_b

    spread_std = spread.rolling(window=ventana_vol, min_periods=ventana_vol).std()
    zscore = spread / spread_std

    umbral_stop = umbral_entrada * 2.0
    overlap = _overlap_mask(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["umbral_stop"] = umbral_stop
    out["overlap_londres_ny"] = overlap
    return out


def generate_signals(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, ventana_vol, umbral_entrada, umbral_salida, max_barras)
    zscore = ind["zscore"]
    overlap = ind["overlap_londres_ny"]
    umbral_stop = umbral_entrada * 2.0

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = zscore.to_numpy()
    ov = overlap.to_numpy()

    posicion = 0  # 0 = flat, 1 = largo el spread, -1 = corto el spread
    barra_entrada = -1

    for t in range(n):
        zt = z[t]
        if math.isnan(zt):
            continue

        if posicion == 0:
            if ov[t] and zt <= -umbral_entrada:
                entradas_largo.iloc[t] = True
                posicion = 1
                barra_entrada = t
            elif ov[t] and zt >= umbral_entrada:
                entradas_corto.iloc[t] = True
                posicion = -1
                barra_entrada = t

        elif posicion == 1:
            barras_en_posicion = t - barra_entrada
            salir = (zt >= -umbral_salida) or (zt <= -umbral_stop) or (barras_en_posicion >= max_barras)
            if salir:
                salidas_largo.iloc[t] = True
                posicion = 0
                barra_entrada = -1

        elif posicion == -1:
            barras_en_posicion = t - barra_entrada
            salir = (zt <= umbral_salida) or (zt >= umbral_stop) or (barras_en_posicion >= max_barras)
            if salir:
                salidas_corto.iloc[t] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto