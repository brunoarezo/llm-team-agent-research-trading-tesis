import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_tendencia": (50, 250, "int"),
    "ventana_retroceso": (5, 25, "int"),
    "pct_retroceso": (0.5, 2.5, "float"),
    "hold_max": (4, 25, "int"),
}


def indicators(df, ventana_tendencia, ventana_retroceso, pct_retroceso, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(ventana_tendencia).mean()

    # ATR de 20 barras (siempre fijo, no es parámetro libre según la idea)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    # Máximo de las últimas ventana_retroceso barras, sin incluir la barra actual
    # para evitar que el propio cierre defina el máximo que lo compara.
    max_retroceso_prev = close.shift(1).rolling(ventana_retroceso).max()

    retroceso_abs = max_retroceso_prev - close
    retroceso_en_atr = retroceso_abs / atr20

    umbral_retroceso = pct_retroceso * atr20

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr20"] = atr20
    out["max_retroceso_prev"] = max_retroceso_prev
    out["retroceso_abs"] = retroceso_abs
    out["retroceso_en_atr"] = retroceso_en_atr
    out["umbral_retroceso"] = umbral_retroceso
    return out


def generate_signals(df, ventana_tendencia, ventana_retroceso, pct_retroceso, hold_max):
    close = df["close"]
    ind = indicators(df, ventana_tendencia, ventana_retroceso, pct_retroceso, hold_max)

    tendencia_alcista = close > ind["sma_tendencia"]
    retroceso_suficiente = ind["retroceso_abs"] >= ind["umbral_retroceso"]
    retroceso_detenido = close > close.shift(1)

    condiciones_validas = ind["sma_tendencia"].notna() & ind["atr20"].notna() & ind["max_retroceso_prev"].notna()

    entries = tendencia_alcista & retroceso_suficiente & retroceso_detenido & condiciones_validas
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    max_retroceso_prev_vals = ind["max_retroceso_prev"].to_numpy()
    close_vals = close.to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        if i <= last_exit_covered:
            # ya hay una posición abierta cubriendo esta barra; no se reabre
            continue
        nivel_recuperacion = max_retroceso_prev_vals[i]
        limite = min(i + hold_max, n - 1)
        j_exit = None
        for j in range(i + 1, limite + 1):
            if not np.isnan(nivel_recuperacion) and close_vals[j] > nivel_recuperacion:
                j_exit = j
                break
        if j_exit is None:
            j_exit = limite
        exits.iloc[j_exit] = True
        last_exit_covered = j_exit

    return entries, exits