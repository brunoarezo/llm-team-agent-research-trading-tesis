import numpy as np
import pandas as pd

PARAM_SPACE = {
    "fast": (3, 15, "int"),
    "slow": (10, 60, "int"),
    "persist": (0.5, 0.9, "float"),
    "stop_mult": (1.0, 4.0, "float"),
}


def indicators(df, fast, slow, persist, stop_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Retorno log de las últimas `fast` barras (momentum de horizonte corto).
    log_ret_fast = np.log(close / close.shift(fast))

    # Media móvil simple de `slow` barras (filtro de tendencia).
    sma_slow = close.rolling(window=slow, min_periods=slow).mean()

    # Proporción de las últimas `fast` barras con cierre por encima del cierre
    # anterior (confirmación de persistencia del avance).
    up_move = (close > prev_close).astype(float)
    persist_ratio = up_move.rolling(window=fast, min_periods=fast).mean()

    # ATR de `slow` barras (para la parada opcional basada en volatilidad).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_slow = tr.rolling(window=slow, min_periods=slow).mean()

    # Máximo trailing de `slow` barras (solo pasado/actual, sin fuga de
    # información futura) usado como referencia para la parada.
    trailing_max = close.rolling(window=slow, min_periods=slow).max()
    stop_level = trailing_max - stop_mult * atr_slow

    out = pd.DataFrame(
        {
            "log_ret_fast": log_ret_fast,
            "sma_slow": sma_slow,
            "persist_ratio": persist_ratio,
            "atr_slow": atr_slow,
            "trailing_max": trailing_max,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast, slow, persist, stop_mult):
    ind = indicators(df, fast, slow, persist, stop_mult)
    close = df["close"]

    log_ret_fast = ind["log_ret_fast"]
    sma_slow = ind["sma_slow"]
    persist_ratio = ind["persist_ratio"]
    stop_level = ind["stop_level"]

    entries = (
        (log_ret_fast > 0)
        & (close > sma_slow)
        & (persist_ratio > persist)
    ).fillna(False)

    exits = (
        (close < sma_slow)
        | (log_ret_fast < 0)
        | (close < stop_level)
    ).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits