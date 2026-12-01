import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ma": (10, 48, "int"),
    "k_sd": (1.0, 3.5, "float"),
    "absorb_min": (0.2, 0.6, "float"),
    "hold_bars": (4, 24, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def indicators(df, n_ma, k_sd, absorb_min, hold_bars, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    m = close.rolling(n_ma, min_periods=n_ma).mean()
    sd = close.rolling(n_ma, min_periods=n_ma).std()

    z = (close - m) / sd.replace(0, np.nan)

    eps = 1e-9
    rango = (high - low)
    absorcion = (close - low) / (rango + eps)

    hour = df.index.hour
    en_ventana = pd.Series((hour >= 18) & (hour <= 22), index=df.index)

    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_n = max(int(round(n_ma / 2)), 5)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    umbral_caida = m - k_sd * sd

    out = pd.DataFrame(index=df.index)
    out["m"] = m
    out["sd"] = sd
    out["z"] = z
    out["absorcion"] = absorcion
    out["en_ventana"] = en_ventana.astype(float)
    out["atr"] = atr
    out["umbral_caida"] = umbral_caida
    return out


def generate_signals(df, n_ma, k_sd, absorb_min, hold_bars, stop_k):
    ind = indicators(df, n_ma, k_sd, absorb_min, hold_bars, stop_k)

    close = df["close"]
    low = df["low"]

    cond_ventana = ind["en_ventana"].astype(bool)
    cond_caida = close < ind["umbral_caida"]
    cond_absorcion = ind["absorcion"] > absorb_min

    señal_entrada_bruta = cond_ventana & cond_caida & cond_absorcion & ind["m"].notna() & ind["sd"].notna() & ind["atr"].notna()

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    stop_nivel = -np.inf
    idx = df.index

    señal_arr = señal_entrada_bruta.values
    close_arr = close.values
    low_arr = low.values
    m_arr = ind["m"].values
    atr_arr = ind["atr"].values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for t in range(n - 1):
        if not en_posicion:
            if señal_arr[t]:
                low_señal = low_arr[t]
                atr_t = atr_arr[t]
                stop_nivel = low_señal - stop_k * atr_t
                entradas_arr[t + 1] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            precio_cierre_actual = close_arr[t]
            media_actual = m_arr[t]

            salir = False
            if not np.isnan(media_actual) and precio_cierre_actual >= media_actual:
                salir = True
            elif barras_en_posicion >= hold_bars:
                salir = True
            elif precio_cierre_actual < stop_nivel:
                salir = True

            if salir:
                salidas_arr[t + 1] = True
                en_posicion = False
                barras_en_posicion = 0
                stop_nivel = -np.inf

    entradas = pd.Series(entradas_arr, index=idx)
    salidas = pd.Series(salidas_arr, index=idx)

    return entradas, salidas