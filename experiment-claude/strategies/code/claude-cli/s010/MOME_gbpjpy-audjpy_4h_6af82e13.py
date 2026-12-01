import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_mom": (100, 300, "int"),
    "ventana_media": (20, 100, "int"),
}


def indicators(df_a, df_b, ventana_mom, ventana_media):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(ventana_media, min_periods=ventana_media).mean()
    variacion = spread - spread.shift(ventana_mom)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["variacion"] = variacion
    out["por_encima_media"] = spread > media
    out["variacion_positiva"] = variacion > 0
    return out


def generate_signals(df_a, df_b, ventana_mom, ventana_media):
    ind = indicators(df_a, df_b, ventana_mom, ventana_media)

    variacion_valida = ind["variacion"].notna()
    media_valida = ind["media"].notna()
    valido = variacion_valida & media_valida

    largo_cond = valido & ind["variacion_positiva"] & ind["por_encima_media"]
    corto_cond = valido & (~ind["variacion_positiva"]) & (~ind["por_encima_media"])

    entradas_largo = largo_cond & (~largo_cond.shift(1, fill_value=False))
    entradas_corto = corto_cond & (~corto_cond.shift(1, fill_value=False))

    salidas_largo = (~largo_cond) & largo_cond.shift(1, fill_value=False)
    salidas_corto = (~corto_cond) & corto_cond.shift(1, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto