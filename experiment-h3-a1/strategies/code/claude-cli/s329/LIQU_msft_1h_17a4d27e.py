import pandas as pd
import numpy as np

PARAM_SPACE = {
    "periodo_n": (60, 200, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "factor_rango": (1.0, 2.0, "float"),
    "barras_salida": (2, 10, "int"),
}


def indicators(df, periodo_n, k_desv, factor_rango, barras_salida):
    ret_barra = (df["close"] - df["open"]) / df["open"]
    desv_ret = ret_barra.rolling(periodo_n, min_periods=periodo_n).std()
    rango_barra = df["high"] - df["low"]
    rango_medio = rango_barra.rolling(periodo_n, min_periods=periodo_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["desv_ret"] = desv_ret
    out["umbral_caida"] = -k_desv * desv_ret
    out["rango_barra"] = rango_barra
    out["rango_medio"] = rango_medio
    out["rango_min_requerido"] = rango_medio * factor_rango
    return out


def generate_signals(df, periodo_n, k_desv, factor_rango, barras_salida):
    ind = indicators(df, periodo_n, k_desv, factor_rango, barras_salida)

    caida_profunda = ind["ret_barra"] < ind["umbral_caida"]
    expansion_rango = ind["rango_barra"] > ind["rango_min_requerido"]

    entries = (caida_profunda & expansion_rango).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        if i == 0:
            continue
        nivel_recuperacion = close[i - 1]
        limite = min(i + barras_salida, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close[j] > nivel_recuperacion:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits