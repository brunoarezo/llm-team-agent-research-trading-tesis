import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (80, 260, "int"),
    "n_corto": (10, 40, "int"),
    "k_ret": (0.5, 2.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_largo, n_corto, k_ret, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    returns = close.pct_change()
    std_ret_corto = returns.rolling(n_corto).std()

    umbral_retroceso = sma_corto - k_ret * std_ret_corto * close

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["std_ret_corto"] = std_ret_corto
    out["umbral_retroceso"] = umbral_retroceso
    return out


def generate_signals(df, n_largo, n_corto, k_ret, hold_max):
    close = df["close"]

    ind = indicators(df, n_largo, n_corto, k_ret, hold_max)
    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    umbral_retroceso = ind["umbral_retroceso"]

    tendencia_alcista = close > sma_largo
    retroceso = close < umbral_retroceso

    entradas_raw = (tendencia_alcista & retroceso).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    entradas_arr = entradas_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_corto_arr = sma_corto.to_numpy()

    for i in range(n):
        if not en_posicion:
            if entradas_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida_por_media = (
                not np.isnan(sma_corto_arr[i]) and close_arr[i] > sma_corto_arr[i]
            )
            salida_por_tiempo = barras_en_posicion >= hold_max
            if salida_por_media or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits