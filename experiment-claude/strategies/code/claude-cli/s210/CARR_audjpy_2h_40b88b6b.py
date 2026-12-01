import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_devengo": (18, 23, "int"),
    "tendencia_n": (10, 60, "int"),
    "retroceso_max": (0.5, 4.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_devengo, tendencia_n, retroceso_max, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia (estructura alcista intacta si close > sma_tendencia)
    sma_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    # ATR de 14 barras (fijo, no es parámetro libre) para medir el retroceso en unidades de volatilidad
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Máximo de tendencia_n barras (incluye la barra actual, solo pasado) y retroceso desde ese máximo
    max_tendencia = high.rolling(tendencia_n, min_periods=tendencia_n).max()
    retroceso = max_tendencia - close
    retroceso_umbral = retroceso_max * atr14

    # Marca de la barra que cierra en el corte de devengo diario (hora UTC del índice)
    es_barra_devengo = (df.index.hour == hora_devengo).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr14"] = atr14
    out["max_tendencia"] = max_tendencia
    out["retroceso"] = retroceso
    out["retroceso_umbral"] = retroceso_umbral
    out["es_barra_devengo"] = es_barra_devengo
    return out


def generate_signals(df, hora_devengo, tendencia_n, retroceso_max, hold_bars):
    ind = indicators(df, hora_devengo, tendencia_n, retroceso_max, hold_bars)
    close = df["close"]

    estructura_alcista = close > ind["sma_tendencia"]
    sin_liquidacion = ind["retroceso"] < ind["retroceso_umbral"]
    es_barra_devengo = ind["es_barra_devengo"] > 0.5

    entries = (es_barra_devengo & estructura_alcista & sin_liquidacion).fillna(False)
    entries = entries.astype(bool)

    # Salida por tiempo: hold_bars barras de 2h después de la entrada (desplazamiento hacia
    # adelante en el tiempo desde una señal ya conocida, no usa información futura)
    salida_tiempo = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada si se rompe la estructura de tendencia
    salida_tendencia = (close < ind["sma_tendencia"]).fillna(False).astype(bool)

    exits = (salida_tiempo | salida_tendencia).astype(bool)

    return entries, exits