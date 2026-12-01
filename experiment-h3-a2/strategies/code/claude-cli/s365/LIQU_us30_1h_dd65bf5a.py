import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "cierre_bajo": (0.1, 0.4, "float"),
    "n_min": (3, 20, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_atr, k_rango, cierre_bajo, n_min, hold_max):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango_barra = high - low

    # ATR calculado hasta la barra ANTERIOR (sin incluir la actual)
    atr = rango_barra.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    es_bajista = (close < open_).astype(float)

    denom = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / denom

    rango_extremo = (rango_barra > (k_rango * atr)).astype(float)

    es_minimo_local = (close <= close.rolling(n_min, min_periods=n_min).min()).astype(float)

    punto_medio_barra = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = rango_barra
    out["atr"] = atr
    out["pos_cierre"] = pos_cierre
    out["rango_extremo"] = rango_extremo
    out["es_bajista"] = es_bajista
    out["es_minimo_local"] = es_minimo_local
    out["punto_medio_barra"] = punto_medio_barra

    return out


def generate_signals(df, n_atr, k_rango, cierre_bajo, n_min, hold_max):
    ind = indicators(df, n_atr, k_rango, cierre_bajo, n_min, hold_max)

    cond_rango = ind["rango_barra"] > (k_rango * ind["atr"])
    cond_bajista = df["close"] < df["open"]
    cond_cierre_bajo = ind["pos_cierre"] < cierre_bajo
    cond_minimo_local = df["close"] <= df["close"].rolling(n_min, min_periods=n_min).min()

    señal = cond_rango & cond_bajista & cond_cierre_bajo & cond_minimo_local
    señal = señal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    señal_vals = señal.values

    in_position = False
    bars_in_pos = 0
    punto_medio_entrada = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            salir = (close[i] > punto_medio_entrada) or (bars_in_pos >= hold_max)
            if salir:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                punto_medio_entrada = np.nan
            continue

        # Entrada en la apertura de la barra siguiente a la señal:
        # si la barra anterior tuvo señal, entramos en esta barra.
        if i > 0 and señal_vals[i - 1]:
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            punto_medio_entrada = (high[i - 1] + low[i - 1]) / 2.0

    return entries, exits