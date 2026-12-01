import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "ma_largo": (50, 200, "int"),
    "hold_max": (5, 40, "int"),
    "atr_mult": (0.7, 1.5, "float"),
}


def indicators(df, ma_n, k_desv, ma_largo, hold_max, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_n_series = close.rolling(ma_n, min_periods=ma_n).mean()
    std_n_series = close.rolling(ma_n, min_periods=ma_n).std()
    banda_inferior = ma_n_series - k_desv * std_n_series

    ma_largo_series = close.rolling(ma_largo, min_periods=ma_largo).mean()
    tendencia_alcista = ma_n_series > ma_largo_series

    prev_close = close.shift(1)
    rango_verdadero = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_media20 = rango_verdadero.rolling(20, min_periods=20).mean()
    expansion = rango_verdadero > atr_mult * tr_media20

    z_score = (close - ma_n_series) / std_n_series

    out = pd.DataFrame(index=df.index)
    out["ma_n"] = ma_n_series
    out["std_n"] = std_n_series
    out["banda_inferior"] = banda_inferior
    out["ma_largo"] = ma_largo_series
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["rango_verdadero"] = rango_verdadero
    out["tr_media20"] = tr_media20
    out["expansion"] = expansion.astype(float)
    out["z_score"] = z_score

    entrada_cruda = (
        (close < banda_inferior) & tendencia_alcista & expansion
    ).fillna(False)
    out["entrada_cruda"] = entrada_cruda.astype(float)

    return out


def generate_signals(df, ma_n, k_desv, ma_largo, hold_max, atr_mult):
    ind = indicators(df, ma_n, k_desv, ma_largo, hold_max, atr_mult)

    close = df["close"]
    ma_n_series = ind["ma_n"]
    entrada_cruda = ind["entrada_cruda"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    ma_vals = ma_n_series.values
    entrada_vals = entrada_cruda.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            ma_actual = ma_vals[i]
            cruce_vuelta = (not np.isnan(ma_actual)) and close_vals[i] > ma_actual
            tiempo_agotado = barras_en_posicion >= hold_max
            if cruce_vuelta or tiempo_agotado:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits