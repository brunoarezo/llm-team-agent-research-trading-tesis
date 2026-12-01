import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_rango": (20, 300, "int"),
    "pct_rango": (0.80, 0.99, "float"),
    "frac_recuperacion": (0.2, 0.7, "float"),
    "hold_max": (2, 24, "int"),
}


def indicators(df, ventana_rango, pct_rango, frac_recuperacion, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = (high - low) / close
    rango_percentil = rango.rolling(ventana_rango, min_periods=ventana_rango).quantile(pct_rango)

    retorno_barra = close / open_ - 1.0

    denom = (high - low).replace(0.0, np.nan)
    recuperacion = (close - low) / denom

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_percentil"] = rango_percentil
    out["retorno_barra"] = retorno_barra
    out["recuperacion"] = recuperacion
    return out


def generate_signals(df, ventana_rango, pct_rango, frac_recuperacion, hold_max):
    ind = indicators(df, ventana_rango, pct_rango, frac_recuperacion, hold_max)

    rango_excepcional = ind["rango"] > ind["rango_percentil"]
    fue_venta = ind["retorno_barra"] < 0.0
    ya_recupero = ind["recuperacion"] > frac_recuperacion

    senal_barra = rango_excepcional & fue_venta & ya_recupero
    senal_barra = senal_barra.fillna(False)

    entries = senal_barra.shift(1).fillna(False).astype(bool)

    high = df["high"]
    close = df["close"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    high_senal = np.nan

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if close_arr[i] > high_senal or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                high_senal = np.nan

        if entries_arr[i] and not en_posicion:
            en_posicion = True
            barras_en_posicion = 0
            high_senal = high_arr[i - 1] if i > 0 else high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits