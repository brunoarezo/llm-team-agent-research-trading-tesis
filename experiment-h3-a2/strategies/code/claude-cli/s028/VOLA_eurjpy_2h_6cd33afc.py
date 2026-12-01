import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (5, 30, "int"),
    "k_exp": (1.0, 3.0, "float"),
    "n_ctx": (5, 50, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_periodo, k_exp, n_ctx, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    close_prev = close.shift(1)

    # True range de la barra ya cerrada (usa solo high/low/close actuales y close previo)
    tr = np.maximum(
        high - low,
        np.maximum((high - close_prev).abs(), (low - close_prev).abs()),
    )

    # ATR "materializado": media móvil de tr desplazada una barra, de modo que
    # atr_prev en la fila i NO incluye el tr de la propia barra i.
    atr_raw = tr.rolling(atr_periodo).mean()
    atr_prev = atr_raw.shift(1)

    # Posición del cierre dentro del rango de su propia barra (ya cerrada).
    rng = high - low
    range_position = (close - low) / rng.replace(0, np.nan)

    # Mínimo de contexto reciente de cierres (incluye el cierre de la barra actual,
    # que ya está cerrado en el momento de evaluar la señal).
    ctx_min = close.rolling(n_ctx).min()

    # Ratio de expansión de rango, útil para depurar el umbral k_exp.
    expansion_ratio = tr / atr_prev.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_prev": atr_prev,
            "range_position": range_position,
            "ctx_min": ctx_min,
            "expansion_ratio": expansion_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_periodo, k_exp, n_ctx, hold_bars):
    ind = indicators(df, atr_periodo, k_exp, n_ctx, hold_bars)

    tr = ind["tr"]
    atr_prev = ind["atr_prev"]
    range_position = ind["range_position"]
    ctx_min = ind["ctx_min"]

    # (a) expansión de rango en la barra recién cerrada
    expansion = tr > (k_exp * atr_prev)
    # (b) cierre en la mitad inferior de su propio rango (presión vendedora agotada)
    lower_half = range_position < 0.5
    # (c) filtro de no-tendencia bajista estructural
    no_downtrend = df["close"] > ctx_min

    raw_entry = (expansion & lower_half & no_downtrend).fillna(False).astype(bool)

    # Señal de normalización de volatilidad (para la salida)
    normalization = (tr < atr_prev).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    raw_entry_vals = raw_entry.values
    normalization_vals = normalization.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if normalization_vals[i] or bars_since_entry >= hold_bars:
                exits.iloc[i] = True
                in_position = False

    return entries, exits