import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (6, 40, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "sma_salida": (10, 40, "int"),
    "hold_max": (5, 60, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_caida, k_caida, sma_salida, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    tr = high - low
    atr_n = tr.rolling(50, min_periods=50).mean() / close

    close_prev = close.shift(n_caida)
    ret = (close - close_prev) / close_prev

    vol_max_caida = volume.rolling(n_caida, min_periods=n_caida).max()
    tics_agotados = volume < vol_max_caida

    midpoint = (high + low) / 2.0
    demanda_absorbe = close > midpoint

    sma20 = close.rolling(sma_salida, min_periods=sma_salida).mean()

    caida_escalada = ret <= -k_caida * atr_n

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["atr_n"] = atr_n
    out["vol_max_caida"] = vol_max_caida
    out["tics_agotados"] = tics_agotados.astype(float)
    out["midpoint"] = midpoint
    out["demanda_absorbe"] = demanda_absorbe.astype(float)
    out["sma20"] = sma20
    out["caida_escalada"] = caida_escalada.astype(float)
    return out


def generate_signals(df, n_caida, k_caida, sma_salida, hold_max, stop_atr):
    ind = indicators(df, n_caida, k_caida, sma_salida, hold_max, stop_atr)
    close = df["close"]

    valid = ind["atr_n"].notna() & ind["ret"].notna() & ind["vol_max_caida"].notna() & ind["sma20"].notna()

    condicion_entrada = (
        (ind["caida_escalada"] > 0)
        & (ind["tics_agotados"] > 0)
        & (ind["demanda_absorbe"] > 0)
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    atr_entrada = np.nan
    barras_en_posicion = 0

    close_vals = close.values
    sma_vals = ind["sma20"].values
    atr_vals = ind["atr_n"].values
    cond_vals = condicion_entrada.values

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            precio_actual = close_vals[i]
            sma_actual = sma_vals[i]

            salida = False
            if not np.isnan(sma_actual) and precio_actual >= sma_actual:
                salida = True
            if barras_en_posicion >= hold_max:
                salida = True
            stop_nivel = precio_entrada - stop_atr * atr_entrada * precio_entrada
            if precio_actual <= stop_nivel:
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                atr_entrada = np.nan
                barras_en_posicion = 0
        else:
            if cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                atr_entrada = atr_vals[i]
                barras_en_posicion = 0

    return entries, exits