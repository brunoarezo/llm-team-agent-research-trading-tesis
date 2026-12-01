import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (30, 150, "int"),
    "umbral_rsi": (30.0, 55.0, "float"),
    "umbral_salida_rsi": (50.0, 75.0, "float"),
    "periodo_rsi": (7, 21, "int"),
    "hold_max": (5, 40, "int"),
}


def _rsi(close, periodo):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = -delta.clip(upper=0.0)
    media_ganancia = ganancia.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    media_perdida = perdida.ewm(alpha=1.0 / periodo, adjust=False, min_periods=periodo).mean()
    rs = media_ganancia / media_perdida.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(media_perdida != 0.0, 100.0)
    return rsi


def indicators(df, ventana_tendencia, umbral_rsi, umbral_salida_rsi, periodo_rsi, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_tendencia = close.rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()
    rsi = _rsi(close, periodo_rsi)
    tendencia_alcista = close > sma_tendencia
    vela_alcista = close > open_

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["rsi"] = rsi
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["vela_alcista"] = vela_alcista.astype(float)
    out["umbral_rsi"] = umbral_rsi
    out["umbral_salida_rsi"] = umbral_salida_rsi
    return out


def generate_signals(df, ventana_tendencia, umbral_rsi, umbral_salida_rsi, periodo_rsi, hold_max):
    close = df["close"]
    open_ = df["open"]

    sma_tendencia = close.rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()
    rsi = _rsi(close, periodo_rsi)

    tendencia_alcista = close > sma_tendencia
    retroceso = rsi < umbral_rsi
    vela_alcista = close > open_

    entries = (tendencia_alcista & retroceso & vela_alcista).fillna(False)

    tendencia_rota = (close < sma_tendencia).fillna(False)
    recuperacion = (rsi > umbral_salida_rsi).fillna(False)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    entries_arr = entries.to_numpy()
    tendencia_rota_arr = tendencia_rota.to_numpy()
    recuperacion_arr = recuperacion.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            salir = tendencia_rota_arr[i] or recuperacion_arr[i] or (barras_en_posicion >= hold_max)
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        elif entries_arr[i]:
            en_posicion = True
            barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits