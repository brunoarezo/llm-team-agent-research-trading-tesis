import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (60, 250, "int"),
    "ma_corta": (5, 40, "int"),
    "ventana_rsi": (5, 21, "int"),
    "umbral_rsi": (30, 50, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_larga, ma_corta, ventana_rsi, umbral_rsi, hold_max):
    close = df["close"]

    ma_larga_s = close.rolling(ma_larga).mean()
    ma_corta_s = close.rolling(ma_corta).mean()
    ma_larga_prev = ma_larga_s.shift(ma_larga)
    pendiente_larga = ma_larga_s - ma_larga_prev

    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = (-delta).clip(lower=0.0)
    media_ganancia = ganancia.ewm(alpha=1.0 / ventana_rsi, adjust=False, min_periods=ventana_rsi).mean()
    media_perdida = perdida.ewm(alpha=1.0 / ventana_rsi, adjust=False, min_periods=ventana_rsi).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.fillna(50.0)

    regimen_tendencia = (close > ma_larga_s) & (pendiente_larga > 0)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga_s
    out["ma_corta"] = ma_corta_s
    out["pendiente_larga"] = pendiente_larga
    out["rsi"] = rsi
    out["regimen_tendencia"] = regimen_tendencia.astype(float)
    return out


def generate_signals(df, ma_larga, ma_corta, ventana_rsi, umbral_rsi, hold_max):
    close = df["close"]
    ind = indicators(df, ma_larga, ma_corta, ventana_rsi, umbral_rsi, hold_max)

    regimen = ind["regimen_tendencia"] > 0.5
    retroceso = close < ind["ma_corta"]
    rsi_bajo = ind["rsi"] < umbral_rsi

    entries_raw = regimen & retroceso & rsi_bajo
    reentrada = close > ind["ma_corta"]
    rotura = close < ind["ma_larga"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_arr = entries_raw.to_numpy()
    reentrada_arr = reentrada.to_numpy()
    rotura_arr = rotura.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                entries_out[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salida = reentrada_arr[i] or rotura_arr[i] or (barras_en_pos >= hold_max)
            if salida:
                exits_out[i] = True
                en_posicion = False
                barras_en_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits