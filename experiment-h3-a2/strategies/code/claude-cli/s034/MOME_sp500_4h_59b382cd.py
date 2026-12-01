import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (3, 30, "int"),
    "n_rango": (10, 60, "int"),
    "umbral_alto": (0.55, 0.95, "float"),
    "n_filtro": (10, 100, "int"),
}


def indicators(df, n_mom, n_rango, umbral_alto, n_filtro):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las ultimas n_mom barras (usa solo datos hasta t)
    mom_return = close.pct_change(periods=n_mom)

    # Rango de las ultimas n_rango barras (incluye la barra actual, ya cerrada)
    roll_min = low.rolling(window=n_rango, min_periods=n_rango).min()
    roll_max = high.rolling(window=n_rango, min_periods=n_rango).max()
    rango = roll_max - roll_min

    pos_en_rango = (close - roll_min) / rango.replace(0, np.nan)

    # Media movil simple de n_filtro barras
    sma_filtro = close.rolling(window=n_filtro, min_periods=n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["mom_return"] = mom_return
    out["roll_min"] = roll_min
    out["roll_max"] = roll_max
    out["pos_en_rango"] = pos_en_rango
    out["sma_filtro"] = sma_filtro
    out["close_sobre_sma"] = close - sma_filtro

    return out


def generate_signals(df, n_mom, n_rango, umbral_alto, n_filtro):
    close = df["close"]
    ind = indicators(df, n_mom, n_rango, umbral_alto, n_filtro)

    mom_ok = ind["mom_return"] > 0
    rango_alto_ok = ind["pos_en_rango"] >= umbral_alto
    filtro_ok = close > ind["sma_filtro"]

    entries = (mom_ok & rango_alto_ok & filtro_ok).fillna(False)

    # Salida 1: la posicion en rango cae por debajo del extremo bajo simetrico
    perdida_extremo = ind["pos_en_rango"] < (1.0 - umbral_alto)

    # Salida 2: el close cruza a la baja la media de n_filtro barras
    sma = ind["sma_filtro"]
    cruce_bajista = (close < sma) & (close.shift(1) >= sma.shift(1))

    exits = (perdida_extremo | cruce_bajista).fillna(False)

    return entries, exits