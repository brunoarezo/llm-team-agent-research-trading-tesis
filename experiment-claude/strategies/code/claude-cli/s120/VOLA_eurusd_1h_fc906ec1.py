import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (10, 60, "int"),
    "mult_rango": (1.2, 3.0, "float"),
    "ratio_max": (0.15, 0.55, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, n_med, mult_rango, ratio_max, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    cuerpo = (close - open_).abs()

    mediana_rango = rango.shift(1).rolling(window=n_med, min_periods=n_med).median()

    ratio_cuerpo_rango = cuerpo / rango.replace(0, np.nan)

    punto_medio = (high + low) / 2.0

    expansion = rango > (mult_rango * mediana_rango)
    churn = ratio_cuerpo_rango < ratio_max
    cierre_bajo = close < punto_medio

    señal = expansion & churn & cierre_bajo

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["cuerpo"] = cuerpo
    out["mediana_rango"] = mediana_rango
    out["ratio_cuerpo_rango"] = ratio_cuerpo_rango
    out["punto_medio"] = punto_medio
    out["expansion"] = expansion
    out["churn"] = churn
    out["cierre_bajo"] = cierre_bajo
    out["señal"] = señal

    return out


def generate_signals(df, n_med, mult_rango, ratio_max, hold_bars):
    ind = indicators(df, n_med, mult_rango, ratio_max, hold_bars)

    señal = ind["señal"].fillna(False)
    punto_medio = ind["punto_medio"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    señal_arr = señal.to_numpy()
    high_arr = df["high"].to_numpy()
    punto_medio_arr = punto_medio.to_numpy()

    en_posicion = False
    barra_entrada = -1
    objetivo_salida = np.nan

    for i in range(n):
        if not en_posicion:
            if i > 0 and señal_arr[i - 1]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                objetivo_salida = punto_medio_arr[i - 1]
        else:
            tocado_objetivo = high_arr[i] >= objetivo_salida
            por_tiempo = (i - barra_entrada) >= hold_bars
            if tocado_objetivo or por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                objetivo_salida = np.nan

    return entries, exits