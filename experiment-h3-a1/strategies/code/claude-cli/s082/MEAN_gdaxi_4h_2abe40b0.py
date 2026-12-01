import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (60, 200, "int"),
    "ventana_banda": (10, 40, "int"),
    "k_banda": (1.2, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ventana_tendencia, ventana_banda, k_banda, hold_max):
    close = df["close"]

    media_tendencia = close.rolling(ventana_tendencia).mean()
    media_banda = close.rolling(ventana_banda).mean()
    desv_banda = close.rolling(ventana_banda).std()
    banda_inferior = media_banda - k_banda * desv_banda

    out = pd.DataFrame(index=df.index)
    out["media_tendencia"] = media_tendencia
    out["media_banda"] = media_banda
    out["desv_banda"] = desv_banda
    out["banda_inferior"] = banda_inferior
    out["tendencia_alcista"] = close > media_tendencia
    out["retroceso_extremo"] = close < banda_inferior
    out["rebote"] = close > close.shift(1)

    return out


def generate_signals(df, ventana_tendencia, ventana_banda, k_banda, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_tendencia, ventana_banda, k_banda, hold_max)

    condicion_entrada = (
        ind["tendencia_alcista"]
        & ind["retroceso_extremo"]
        & ind["rebote"]
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    media_banda = ind["media_banda"].values
    media_tendencia = ind["media_tendencia"].values
    cierre = close.values
    cond_entrada = condicion_entrada.values

    validas = ~(
        ind["media_tendencia"].isna()
        | ind["media_banda"].isna()
        | ind["desv_banda"].isna()
    ).values

    for i in range(n):
        if not validas[i]:
            continue

        if not en_posicion:
            if cond_entrada[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            objetivo_alcanzado = cierre[i] >= media_banda[i]
            estructura_rota = cierre[i] < media_tendencia[i]
            tiempo_agotado = barras_en_posicion >= hold_max

            if objetivo_alcanzado or estructura_rota or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entries, exits