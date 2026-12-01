import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 60, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "mult_tics": (1.2, 4.0, "float"),
    "hold_max": (2, 8, "int"),
}


def indicators(df, ventana, k_caida, mult_tics, hold_max):
    close = df["close"]
    ret = close.pct_change()

    std_ret = ret.rolling(ventana, min_periods=ventana).std()

    volumen = df["volume"]
    mediana_vol = volumen.rolling(ventana, min_periods=ventana).median()
    ratio_vol = volumen / mediana_vol

    umbral_caida = -k_caida * std_ret

    punto_medio_barra = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(index=df.index)
    out["retorno"] = ret
    out["std_retorno"] = std_ret
    out["umbral_caida"] = umbral_caida
    out["ratio_volumen_tics"] = ratio_vol
    out["punto_medio_barra"] = punto_medio_barra
    return out


def generate_signals(df, ventana, k_caida, mult_tics, hold_max):
    ind = indicators(df, ventana, k_caida, mult_tics, hold_max)

    caida_confirmada = ind["retorno"] < ind["umbral_caida"]
    reposicion_tics = ind["ratio_volumen_tics"] >= mult_tics

    entries = (caida_confirmada & reposicion_tics).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    punto_medio = ind["punto_medio_barra"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        objetivo = punto_medio.iloc[i]
        limite = min(i + hold_max, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close.iloc[j] >= objetivo:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits