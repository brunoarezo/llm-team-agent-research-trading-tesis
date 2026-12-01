import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_banda": (10, 40, "int"),
    "mult_banda": (1.0, 3.0, "float"),
    "frac_reabsorcion": (0.2, 0.7, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ventana_banda, mult_banda, frac_reabsorcion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(ventana_banda, min_periods=ventana_banda).mean()
    desvio = close.rolling(ventana_banda, min_periods=ventana_banda).std()
    banda_inferior = media - mult_banda * desvio

    rango = high - low
    rango_medio = rango.rolling(ventana_banda, min_periods=ventana_banda).mean()

    cierre_bajo_banda = (close < banda_inferior).astype(int)
    doble_cierre_bajo_banda = (
        cierre_bajo_banda.rolling(2, min_periods=2).sum() == 2
    ).astype(int)

    reabsorcion = close - low
    umbral_reabsorcion = frac_reabsorcion * rango
    reabsorcion_ok = (reabsorcion > umbral_reabsorcion).astype(int)

    rango_expandido = (rango > rango_medio).astype(int)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["desvio"] = desvio
    out["banda_inferior"] = banda_inferior
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["doble_cierre_bajo_banda"] = doble_cierre_bajo_banda
    out["reabsorcion_ok"] = reabsorcion_ok
    out["rango_expandido"] = rango_expandido

    return out


def generate_signals(df, ventana_banda, mult_banda, frac_reabsorcion, hold_max):
    ind = indicators(df, ventana_banda, mult_banda, frac_reabsorcion, hold_max)
    close = df["close"]

    condicion_entrada = (
        (ind["doble_cierre_bajo_banda"] == 1)
        & (ind["reabsorcion_ok"] == 1)
        & (ind["rango_expandido"] == 1)
    )

    valid = (
        ind["media"].notna()
        & ind["desvio"].notna()
        & ind["rango_medio"].notna()
    )

    entries = (condicion_entrada & valid).fillna(False)

    cruce_sobre_media = close > ind["media"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    entries_arr = entries.to_numpy()
    cruce_arr = cruce_sobre_media.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if cruce_arr[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits