import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Ruptura de volatilidad en EURJPY por expansión de rango verdadero
# tras compresión sostenida del ATR (breakout de rango tipo Donchian).
#
# Nota de diseño: el contrato permite un máximo de 5 parámetros libres. La
# exigencia de "compresión sostenida durante al menos N barras consecutivas"
# se mantiene como parte de la lógica pero con N fijo (COMP_BARS_FIJO = 3),
# ya que los 5 parámetros disponibles se reservan para atr_n, el percentil
# de compresión, el lookback de Donchian (compartido por entrada y salida),
# el múltiplo de expansión y la barrera temporal de salida.
# ---------------------------------------------------------------------------

COMP_BARS_FIJO = 3  # barras consecutivas mínimas de compresión, fijo (no libre)

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),              # periodo del ATR / rango verdadero
    "pct_compresion": (5.0, 35.0, "float"),  # percentil (sobre 100) de compresión del ATR
    "donchian_n": (10, 50, "int"),        # lookback del canal de ruptura (entrada y salida)
    "mult_expansion": (1.1, 2.5, "float"),   # TR de la barra > mult_expansion * ATR
    "hold_bars": (10, 60, "int"),         # salida por tiempo, en barras
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    a = high - low
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)


def indicators(df, atr_n, pct_compresion, donchian_n, mult_expansion, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentil causal del ATR sobre las últimas 200 barras (incluye la actual,
    # solo usa datos hasta t).
    min_p = max(atr_n * 2, 30)
    atr_umbral = atr.rolling(200, min_periods=min_p).quantile(pct_compresion / 100.0)

    comprimido = atr < atr_umbral
    comprimido_sostenido = (
        comprimido.rolling(COMP_BARS_FIJO, min_periods=COMP_BARS_FIJO).sum()
        == COMP_BARS_FIJO
    )

    # Canal de Donchian con las N barras PREVIAS (excluye la barra actual).
    donchian_high_prev = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    donchian_low_prev = low.shift(1).rolling(donchian_n, min_periods=donchian_n).min()

    expansion_ratio = tr / atr
    ruptura_alcista = close > donchian_high_prev

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_umbral_compresion"] = atr_umbral
    out["comprimido"] = comprimido.astype(float)
    out["comprimido_sostenido"] = comprimido_sostenido.astype(float)
    out["donchian_high_prev"] = donchian_high_prev
    out["donchian_low_prev"] = donchian_low_prev
    out["expansion_ratio"] = expansion_ratio
    out["ruptura_alcista"] = ruptura_alcista.astype(float)

    return out


def generate_signals(df, atr_n, pct_compresion, donchian_n, mult_expansion, hold_bars):
    ind = indicators(df, atr_n, pct_compresion, donchian_n, mult_expansion, hold_bars)

    close = df["close"]

    condicion_entrada_raw = (
        ind["comprimido_sostenido"].astype(bool)
        & ind["ruptura_alcista"].astype(bool)
        & (ind["expansion_ratio"] > mult_expansion)
    ).fillna(False)

    donchian_low_prev = ind["donchian_low_prev"]

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    cond_entrada_vals = condicion_entrada_raw.to_numpy()
    close_vals = close.to_numpy()
    donchian_low_vals = donchian_low_prev.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            low_ref = donchian_low_vals[i]
            salida_precio = (not np.isnan(low_ref)) and (close_vals[i] < low_ref)
            salida_tiempo = barras_en_posicion >= hold_bars
            if salida_precio or salida_tiempo:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada_vals[i] and not np.isnan(donchian_low_vals[i]):
                entradas[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)

    return entries, exits