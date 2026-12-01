import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sobretiro_min": (0.1, 1.0, "float"),
    "cierre_min": (0.3, 0.9, "float"),
    "tenencia": (2, 8, "int"),
}


def indicators(df, sobretiro_min, cierre_min, tenencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    hour = df.index.hour
    es_0800 = (hour == 8)

    close_3 = close.shift(3)
    desplazamiento = close - close_3

    rango_barra = (high - low).replace(0, np.nan)
    posicion_en_rango = (close - low) / rango_barra

    umbral_sobretiro = -sobretiro_min * atr20

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["close_3"] = close_3
    out["desplazamiento"] = desplazamiento
    out["umbral_sobretiro"] = umbral_sobretiro
    out["posicion_en_rango"] = posicion_en_rango
    out["es_0800"] = es_0800
    return out


def generate_signals(df, sobretiro_min, cierre_min, tenencia):
    close = df["close"]
    ind = indicators(df, sobretiro_min, cierre_min, tenencia)

    es_0800 = ind["es_0800"]
    cond_sobretiro = ind["desplazamiento"] <= ind["umbral_sobretiro"]
    cond_cierre_alto = ind["posicion_en_rango"] >= cierre_min

    entrada_candidata = (
        es_0800
        & cond_sobretiro
        & cond_cierre_alto
        & ind["atr20"].notna()
        & ind["close_3"].notna()
        & ind["posicion_en_rango"].notna()
    )

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    hour = df.index.hour

    en_posicion = False
    barras_en_posicion = 0
    nivel_congelado = np.nan

    for i in range(n):
        if not en_posicion:
            if entrada_candidata.iloc[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                nivel_congelado = ind["close_3"].iloc[i]
        else:
            barras_en_posicion += 1
            salir_por_tenencia = barras_en_posicion >= tenencia
            salir_por_recuperacion = close.iloc[i] > nivel_congelado

            if salir_por_tenencia or salir_por_recuperacion:
                if hour[i] == 0:
                    # no se liquida en la barra de 00:00, se difiere a la de 02:00
                    continue
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_congelado = np.nan

    return entradas, salidas