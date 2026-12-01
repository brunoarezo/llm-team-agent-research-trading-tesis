import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_entrada": (5, 40, "int"),
    "ma_regimen": (30, 160, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "canal_salida": (20, 100, "int"),
}


def indicators(df, canal_entrada, ma_regimen, stop_atr, canal_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Canal de entrada: máximo de los closes de las últimas canal_entrada barras (incluye la actual)
    canal_alto_entrada = close.rolling(canal_entrada).max()

    # Media móvil de régimen
    ma_regimen_serie = close.rolling(ma_regimen).mean()

    # ATR(14) clásico, basado en True Range
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # Canal de salida: mínimo de los closes de las últimas canal_salida barras
    canal_bajo_salida = close.rolling(canal_salida).min()

    out = pd.DataFrame(index=df.index)
    out["canal_alto_entrada"] = canal_alto_entrada
    out["ma_regimen"] = ma_regimen_serie
    out["atr14"] = atr14
    out["canal_bajo_salida"] = canal_bajo_salida
    return out


def generate_signals(df, canal_entrada, ma_regimen, stop_atr, canal_salida):
    close = df["close"]
    ind = indicators(df, canal_entrada, ma_regimen, stop_atr, canal_salida)

    canal_alto_entrada = ind["canal_alto_entrada"]
    ma_regimen_serie = ind["ma_regimen"]
    atr14 = ind["atr14"]
    canal_bajo_salida = ind["canal_bajo_salida"]

    valido = canal_alto_entrada.notna() & ma_regimen_serie.notna() & atr14.notna() & canal_bajo_salida.notna()

    ruptura = close >= canal_alto_entrada
    sobre_regimen = close > ma_regimen_serie
    entries_raw = ruptura & sobre_regimen & valido

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    nivel_stop = np.nan

    close_vals = close.values
    entries_raw_vals = entries_raw.values
    atr_vals = atr14.values
    canal_bajo_vals = canal_bajo_salida.values
    valido_vals = valido.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        c = close_vals[i]

        if en_posicion:
            canal_sal = canal_bajo_vals[i]
            if valido_vals[i] and ((c <= nivel_stop) or (c <= canal_sal)):
                exits_arr[i] = True
                en_posicion = False
                precio_entrada = np.nan
                nivel_stop = np.nan
            continue

        if entries_raw_vals[i]:
            entries_arr[i] = True
            en_posicion = True
            precio_entrada = c
            nivel_stop = precio_entrada - stop_atr * atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits