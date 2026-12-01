import pandas as pd
import numpy as np

PARAM_SPACE = {
    "fast_n": (5, 40, "int"),
    "slow_n": (30, 120, "int"),
    "slope_n": (3, 20, "int"),
    "exit_n": (5, 40, "int"),
}


def indicators(df, fast_n, slow_n, slope_n, exit_n):
    close = df["close"]
    low = df["low"]

    ma_fast = close.rolling(fast_n, min_periods=fast_n).mean()
    ma_slow = close.rolling(slow_n, min_periods=slow_n).mean()

    # Pendiente de ma_slow: diferencia contra su valor de hace slope_n barras.
    slope_slow = ma_slow - ma_slow.shift(slope_n)

    # Canal de Donchian (mínimo) construido SOLO con barras previas a la
    # actual (shift(1)) para que la barra en curso pueda romperlo.
    donchian_low = low.rolling(exit_n, min_periods=exit_n).min().shift(1)

    out = pd.DataFrame(
        {
            "ma_fast": ma_fast,
            "ma_slow": ma_slow,
            "slope_slow": slope_slow,
            "donchian_low": donchian_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_n, slow_n, slope_n, exit_n):
    close = df["close"]
    ind = indicators(df, fast_n, slow_n, slope_n, exit_n)

    ma_fast = ind["ma_fast"]
    ma_slow = ind["ma_slow"]
    slope_slow = ind["slope_slow"]
    donchian_low = ind["donchian_low"]

    valid = ma_fast.notna() & ma_slow.notna() & slope_slow.notna()

    entries = (
        (close > ma_fast)
        & (ma_fast > ma_slow)
        & (slope_slow > 0)
        & valid
    ).fillna(False)

    exit_valid = donchian_low.notna() & ma_fast.notna()
    exits = (
        (close < donchian_low) | (close < ma_fast)
    ) & exit_valid
    exits = exits.fillna(False)

    return entries, exits