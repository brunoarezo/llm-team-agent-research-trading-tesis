import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_largo": (100, 300, "int"),
    "lookback_max": (10, 60, "int"),
    "pullback_min": (0.2, 4.0, "float"),
    "pullback_band": (0.5, 8.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_largo, lookback_max, pullback_min, pullback_band, hold_max):
    close = df["close"]
    high = df["high"]

    # Media larga: define la estructura alcista de fondo.
    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # Máximo previo (excluye la barra actual) sobre el que se mide el retroceso.
    rolling_max = high.rolling(window=lookback_max, min_periods=lookback_max).max().shift(1)

    # Retroceso porcentual desde ese máximo previo (positivo cuando close < rolling_max).
    retroceso_pct = (rolling_max - close) / rolling_max * 100.0

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["rolling_max"] = rolling_max
    out["retroceso_pct"] = retroceso_pct
    return out


def generate_signals(df, ma_largo, lookback_max, pullback_min, pullback_band, hold_max):
    close = df["close"]

    ind = indicators(df, ma_largo, lookback_max, pullback_min, pullback_band, hold_max)
    sma_largo = ind["sma_largo"]
    rolling_max = ind["rolling_max"]
    retroceso_pct = ind["retroceso_pct"]

    # pullback_max se deriva de pullback_min + pullback_band (banda siempre positiva),
    # así el rango [pullback_min, pullback_max] nunca queda invertido ni vacío.
    pullback_max = pullback_min + pullback_band

    estructura_alcista = close > sma_largo
    retroceso_somero = (retroceso_pct >= pullback_min) & (retroceso_pct <= pullback_max)
    confirmacion = close > close.shift(1)

    entries = (estructura_alcista & retroceso_somero & confirmacion).fillna(False)

    # --- Salidas ---
    objetivo_alcanzado = (close > rolling_max).fillna(False)
    estructura_rota = (close < sma_largo).fillna(False)

    # Barras transcurridas desde la última señal de entrada (uso causal: solo
    # propaga hacia adelante información de entradas ya ocurridas).
    posiciones = pd.Series(np.arange(len(df)), index=df.index, dtype="float64")
    ultima_entrada = posiciones.where(entries).ffill()
    barras_desde_entrada = posiciones - ultima_entrada
    limite_tiempo = (barras_desde_entrada >= hold_max).fillna(False)

    exits = (objetivo_alcanzado | estructura_rota | limite_tiempo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits