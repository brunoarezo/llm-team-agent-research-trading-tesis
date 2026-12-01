import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_rapida": (30, 70, "int"),
    "ema_lenta": (150, 250, "int"),
    "vol_lookback_corto": (10, 40, "int"),
    "vol_lookback_largo": (60, 150, "int"),
    "vol_ratio_umbral": (1.0, 2.2, "float"),
}


def indicators(df, ema_rapida, ema_lenta, vol_lookback_corto, vol_lookback_largo, vol_ratio_umbral):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_50 = close.ewm(span=ema_rapida, adjust=False, min_periods=ema_rapida).mean()
    ema_200 = close.ewm(span=ema_lenta, adjust=False, min_periods=ema_lenta).mean()

    returns = close.pct_change()
    vol_corta = returns.rolling(window=vol_lookback_corto, min_periods=vol_lookback_corto).std()
    vol_larga = returns.rolling(window=vol_lookback_largo, min_periods=vol_lookback_largo).std()
    vol_ratio = vol_corta / vol_larga

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr_20 = tr.rolling(window=20, min_periods=20).mean()

    tendencia_alcista = (ema_50 > ema_200) & (close > ema_50) & (close > ema_200)

    out = pd.DataFrame(index=df.index)
    out["ema_50"] = ema_50
    out["ema_200"] = ema_200
    out["vol_corta"] = vol_corta
    out["vol_larga"] = vol_larga
    out["vol_ratio"] = vol_ratio
    out["atr_20"] = atr_20
    out["tendencia_alcista"] = tendencia_alcista
    return out


def generate_signals(df, ema_rapida, ema_lenta, vol_lookback_corto, vol_lookback_largo, vol_ratio_umbral):
    ind = indicators(df, ema_rapida, ema_lenta, vol_lookback_corto, vol_lookback_largo, vol_ratio_umbral)
    close = df["close"]

    ema_50 = ind["ema_50"]
    tendencia_alcista = ind["tendencia_alcista"]
    vol_ratio = ind["vol_ratio"]
    atr_20 = ind["atr_20"]

    filtro_vol = vol_ratio < vol_ratio_umbral

    entries = tendencia_alcista & filtro_vol
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    en_posicion = False
    max_desde_entrada = np.nan

    close_vals = close.values
    high_vals = df["high"].values
    ema50_vals = ema_50.values
    atr_vals = atr_20.values
    entries_vals = entries.values

    salidas = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                max_desde_entrada = high_vals[i]
        else:
            if high_vals[i] > max_desde_entrada:
                max_desde_entrada = high_vals[i]

            salida_media = close_vals[i] < ema50_vals[i]

            atr_actual = atr_vals[i]
            if not np.isnan(atr_actual) and not np.isnan(max_desde_entrada):
                salida_atr = (max_desde_entrada - close_vals[i]) > 2.5 * atr_actual
            else:
                salida_atr = False

            if salida_media or salida_atr:
                salidas[i] = True
                en_posicion = False
                max_desde_entrada = np.nan

    exits = pd.Series(salidas, index=df.index)

    return entries, exits