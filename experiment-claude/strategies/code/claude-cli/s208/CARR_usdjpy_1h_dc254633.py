import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 15, "int"),
    "n_tendencia": (10, 60, "int"),
    "n_retroceso": (5, 30, "int"),
    "umbral_retroceso": (0.2, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_entrada, n_tendencia, n_retroceso, umbral_retroceso, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_retroceso).mean()

    rolling_max = high.rolling(n_retroceso).max()
    retroceso = rolling_max - close

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["rolling_max"] = rolling_max
    out["retroceso"] = retroceso
    out["retroceso_norm"] = retroceso / atr
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, n_tendencia, n_retroceso, umbral_retroceso, hold_bars):
    ind = indicators(df, hora_entrada, n_tendencia, n_retroceso, umbral_retroceso, hold_bars)

    close = df["close"]
    hora = pd.Series(df.index.hour, index=df.index)

    prev_close = close.shift(1)
    prev_sma = ind["sma_tendencia"].shift(1)
    prev_retroceso_norm = ind["retroceso_norm"].shift(1)

    en_ventana = hora == hora_entrada
    tendencia_alcista = prev_close > prev_sma
    retroceso_somero = prev_retroceso_norm < umbral_retroceso

    entries = en_ventana & tendencia_alcista & retroceso_somero
    entries = entries.fillna(False)

    n = len(df)
    idx_pos = np.arange(n)
    entry_positions = idx_pos[entries.values]

    exits = pd.Series(False, index=df.index)

    tendencia_rota = close < ind["sma_tendencia"]
    tendencia_rota_vals = tendencia_rota.fillna(False).values

    for pos in entry_positions:
        salida_tiempo = pos + hold_bars
        limite = min(salida_tiempo, n - 1)
        salida_marcada = False
        for j in range(pos + 1, limite + 1):
            if tendencia_rota_vals[j]:
                exits.iloc[j] = True
                salida_marcada = True
                break
        if not salida_marcada and salida_tiempo < n:
            exits.iloc[salida_tiempo] = True
        elif not salida_marcada and salida_tiempo >= n:
            exits.iloc[n - 1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits