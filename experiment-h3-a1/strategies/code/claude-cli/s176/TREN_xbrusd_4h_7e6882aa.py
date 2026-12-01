import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_donchian": (20, 60, "int"),
    "n_fast": (5, 25, "int"),
    "n_slow": (20, 60, "int"),
    "n_persist": (3, 20, "int"),
    "exit_divisor": (2, 4, "int"),
}


def indicators(df, n_donchian, n_fast, n_slow, n_persist, exit_divisor):
    close = df["close"]

    # Canal de Donchian sobre close, calculado con barras cerradas
    # (excluye la barra actual mediante shift(1))
    donchian_high = close.shift(1).rolling(n_donchian).max()
    exit_window = max(2, n_donchian // exit_divisor)
    donchian_low_exit = close.shift(1).rolling(exit_window).min()

    # Medias móviles rápida y lenta
    sma_fast = close.rolling(n_fast).mean()
    sma_slow = close.rolling(n_slow).mean()

    # Pendiente sostenida: SMA rápida por encima de la lenta durante
    # al menos n_persist barras consecutivas (incluyendo la actual)
    fast_above_slow = (sma_fast > sma_slow).astype(int)
    persist_count = fast_above_slow.groupby(
        (fast_above_slow != fast_above_slow.shift(1)).cumsum()
    ).cumsum()
    sustained_uptrend = (fast_above_slow == 1) & (persist_count >= n_persist)

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["persist_count"] = persist_count
    out["sustained_uptrend"] = sustained_uptrend.astype(int)

    return out


def generate_signals(df, n_donchian, n_fast, n_slow, n_persist, exit_divisor):
    ind = indicators(df, n_donchian, n_fast, n_slow, n_persist, exit_divisor)
    close = df["close"]

    breakout = close > ind["donchian_high"]
    sustained = ind["sustained_uptrend"].astype(bool)

    entries = breakout & sustained

    exit_breakdown = close < ind["donchian_low_exit"]
    exit_cross = ind["sma_fast"] < ind["sma_slow"]

    exits = exit_breakdown | exit_cross

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits