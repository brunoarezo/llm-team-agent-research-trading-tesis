import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (50, 250, "int"),
    "n_rsi": (5, 30, "int"),
    "rsi_umbral": (25.0, 50.0, "float"),
    "rsi_salida": (50.0, 70.0, "float"),
    "max_barras": (10, 100, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    ganancia = delta.clip(lower=0.0)
    perdida = -delta.clip(upper=0.0)
    avg_gain = ganancia.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = perdida.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, n_lento, n_rsi, rsi_umbral, rsi_salida, max_barras):
    close = df["close"]
    media_lenta = close.rolling(window=n_lento, min_periods=n_lento).mean()
    rsi = _rsi(close, n_rsi)
    regimen_alcista = (close > media_lenta).astype(float)

    out = pd.DataFrame(index=df.index)
    out["media_lenta"] = media_lenta
    out["rsi"] = rsi
    out["regimen_alcista"] = regimen_alcista
    out["rsi_umbral"] = rsi_umbral
    out["rsi_salida"] = rsi_salida
    out["max_barras"] = max_barras
    return out


def generate_signals(df, n_lento, n_rsi, rsi_umbral, rsi_salida, max_barras):
    close = df["close"]
    media_lenta = close.rolling(window=n_lento, min_periods=n_lento).mean()
    rsi = _rsi(close, n_rsi)

    regimen_alcista = close > media_lenta
    retroceso = rsi < rsi_umbral

    entradas = (regimen_alcista & retroceso).fillna(False)

    salida_rsi = (rsi > rsi_salida).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)
    entradas_np = entradas.to_numpy()
    salida_rsi_np = salida_rsi.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_rsi_np[i] or barras_en_posicion >= max_barras:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if not en_posicion and entradas_np[i] and not salidas.iloc[i]:
            en_posicion = True
            barras_en_posicion = 0

    return entradas, salidas