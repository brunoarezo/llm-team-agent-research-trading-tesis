import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "atr_periodo": (5, 30, "int"),
    "rango_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, atr_periodo, rango_mult, hold_max):
    # df_a = gbpusd, df_b = eurusd
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std()
    z = (ratio - media) / desv

    prev_close = df_a["close"].shift(1)
    tr = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close).abs(),
            (df_a["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_gbp = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    rango_gbp = (df_a["high"] - df_a["low"]) / atr_gbp

    banda_sup = media + umbral_z * desv
    banda_inf = media - umbral_z * desv

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_gbp"] = atr_gbp
    out["rango_gbp"] = rango_gbp
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, atr_periodo, rango_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, atr_periodo, rango_mult, hold_max)

    ratio = ind["ratio"]
    media = ind["media"]
    rango_gbp = ind["rango_gbp"]
    banda_sup = ind["banda_sup"]
    banda_inf = ind["banda_inf"]

    valido = media.notna() & rango_gbp.notna()

    barato = valido & (ratio < banda_inf) & (rango_gbp > rango_mult)
    caro = valido & (ratio > banda_sup) & (rango_gbp > rango_mult)

    # exclusividad estricta: si por algún motivo coincidieran, se descartan ambas
    conflicto = barato & caro
    barato = barato & ~conflicto
    caro = caro & ~conflicto

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    ratio_vals = ratio.values
    media_vals = media.values
    barato_vals = barato.values
    caro_vals = caro.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            cruce_media = (
                not np.isnan(ratio_vals[i])
                and not np.isnan(media_vals[i])
                and (
                    (posicion == 1 and ratio_vals[i] >= media_vals[i])
                    or (posicion == -1 and ratio_vals[i] <= media_vals[i])
                )
            )
            expirado = barras_en_pos >= hold_max

            if cruce_media or expirado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto