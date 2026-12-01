import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (10, 40, "int"),
    "rsi_n": (5, 25, "int"),
    "rsi_umbral": (25.0, 45.0, "float"),
    "hold_max": (10, 60, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, n_largo, n_corto, rsi_n, rsi_umbral, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()
    sma_corto = close.rolling(n_corto, min_periods=n_corto).mean()
    rsi = _rsi(close, rsi_n)

    regimen_alcista = close > sma_largo
    retroceso = (close < sma_corto) & (rsi < rsi_umbral)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["rsi"] = rsi
    out["regimen_alcista"] = regimen_alcista
    out["retroceso"] = retroceso
    return out


def generate_signals(df, n_largo, n_corto, rsi_n, rsi_umbral, hold_max):
    ind = indicators(df, n_largo, n_corto, rsi_n, rsi_umbral, hold_max)
    close = df["close"]

    setup = ind["regimen_alcista"] & ind["retroceso"]
    # Entrar en la barra siguiente al cumplirse ambas condiciones sobre barras cerradas.
    entry_signal = setup.shift(1).fillna(False).astype(bool)

    retroceso_resuelto = close > ind["sma_corto"]
    regimen_roto = close < ind["sma_largo"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_arr = entry_signal.to_numpy()
    resuelto_arr = retroceso_resuelto.to_numpy()
    roto_arr = regimen_roto.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if entry_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if resuelto_arr[i] or roto_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits