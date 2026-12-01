import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_largo": (60, 200, "int"),
    "ma_medio": (15, 60, "int"),
    "k_banda": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, ma_largo, ma_medio, k_banda, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_medio = close.rolling(ma_medio).mean()
    std_medio = close.rolling(ma_medio).std()
    banda_inferior = sma_medio - k_banda * std_medio

    regimen_activo = (close > sma_largo) & (sma_medio > sma_largo)
    retroceso = close < banda_inferior
    regimen_intacto = close > sma_largo

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_medio"] = sma_medio
    out["std_medio"] = std_medio
    out["banda_inferior"] = banda_inferior
    out["regimen_activo"] = regimen_activo.astype(float)
    out["retroceso"] = retroceso.astype(float)
    out["regimen_intacto"] = regimen_intacto.astype(float)
    return out


def generate_signals(df, ma_largo, ma_medio, k_banda, hold_max):
    close = df["close"]

    sma_largo = close.rolling(ma_largo).mean()
    sma_medio = close.rolling(ma_medio).mean()
    std_medio = close.rolling(ma_medio).std()
    banda_inferior = sma_medio - k_banda * std_medio

    regimen_activo = (close > sma_largo) & (sma_medio > sma_largo)
    retroceso = close < banda_inferior
    regimen_intacto = close > sma_largo

    entries = (regimen_activo & retroceso & regimen_intacto).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    resolucion = (close > sma_medio).fillna(False)
    ruptura_regimen = (~regimen_intacto).fillna(False)

    entries_arr = entries.to_numpy()
    resolucion_arr = resolucion.to_numpy()
    ruptura_arr = ruptura_regimen.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            salir = resolucion_arr[i] or ruptura_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits