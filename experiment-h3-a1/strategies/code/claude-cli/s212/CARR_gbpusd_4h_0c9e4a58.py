import pandas as pd

PARAM_SPACE = {
    "ma_largo": (50, 250, "int"),
    "lookback": (10, 60, "int"),
    "atr_n": (7, 30, "int"),
    "ret_min": (0.2, 1.5, "float"),
    "ret_max": (1.0, 3.5, "float"),
}


def indicators(df, ma_largo, lookback, atr_n, ret_min, ret_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media larga que define si la estructura sigue intacta (barras cerradas).
    sma_largo = close.rolling(window=ma_largo, min_periods=ma_largo).mean()

    # Máximo previo (peak) contra el que se mide el retroceso: máximo de las
    # 'lookback' barras anteriores a la actual, excluyendo la barra en curso
    # mediante shift(1) para no mezclar el máximo con la propia reanudación.
    swing_high = high.rolling(window=lookback, min_periods=lookback).max().shift(1)

    # ATR clásico (Wilder simplificado con media móvil simple), usando solo
    # el cierre de la barra anterior, sin fuga de información futura.
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    # Magnitud del retroceso, en precio y en múltiplos de ATR.
    retroceso = swing_high - close
    retroceso_atr = retroceso / atr

    out = pd.DataFrame(
        {
            "sma_largo": sma_largo,
            "swing_high": swing_high,
            "atr": atr,
            "retroceso": retroceso,
            "retroceso_atr": retroceso_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_largo, lookback, atr_n, ret_min, ret_max):
    ind = indicators(df, ma_largo, lookback, atr_n, ret_min, ret_max)
    close = df["close"]
    prev_close = close.shift(1)

    # (1) Estructura larga intacta: cierre por encima de la media larga.
    cond_estructura = close > ind["sma_largo"]

    # (2) Retroceso somero: entre ret_min y ret_max veces el ATR, medido
    # contra el máximo previo, no contra un extremo de rango.
    cond_retroceso = (ind["retroceso_atr"] >= ret_min) & (ind["retroceso_atr"] <= ret_max)

    # (3) Primer signo de reanudación: cierre actual por encima del anterior.
    cond_reanudacion = close > prev_close

    entries = (cond_estructura & cond_retroceso & cond_reanudacion).fillna(False)

    # Salida por devengo completado: el cierre supera el máximo previo al
    # retroceso; o por ruptura de estructura: cierre por debajo de la media larga.
    exit_devengo = close > ind["swing_high"]
    exit_estructura = close < ind["sma_largo"]

    exits = (exit_devengo | exit_estructura).fillna(False)

    return entries, exits