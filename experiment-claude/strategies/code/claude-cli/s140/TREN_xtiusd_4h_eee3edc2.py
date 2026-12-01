import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entry": (10, 60, "int"),
    "n_exit": (5, 40, "int"),
    "n_slow": (10, 100, "int"),
    "n_slope": (5, 40, "int"),
}


def indicators(df, n_entry, n_exit, n_slow, n_slope):
    close = df["close"]

    # Canal de Donchian para la ruptura de entrada: máximo de las
    # n_entry barras PREVIAS (excluye la barra actual con shift(1)).
    donchian_entry_high = close.rolling(window=n_entry).max().shift(1)

    # Canal de Donchian para la salida: mínimo de las n_exit barras
    # PREVIAS (excluye la barra actual con shift(1)).
    donchian_exit_low = close.rolling(window=n_exit).min().shift(1)

    # Media móvil lenta usada como filtro de pendiente.
    sma_slow = close.rolling(window=n_slow).mean()

    # Valor de la misma media hace n_slope barras (dato ya conocido,
    # no futuro) para medir su pendiente.
    sma_slow_ref = sma_slow.shift(n_slope)

    slope = sma_slow - sma_slow_ref

    out = pd.DataFrame(
        {
            "close": close,
            "donchian_entry_high": donchian_entry_high,
            "donchian_exit_low": donchian_exit_low,
            "sma_slow": sma_slow,
            "sma_slow_ref": sma_slow_ref,
            "slope": slope,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entry, n_exit, n_slow, n_slope):
    ind = indicators(df, n_entry, n_exit, n_slow, n_slope)

    close = ind["close"]

    breakout_up = close > ind["donchian_entry_high"]
    trend_up = ind["slope"] > 0

    entries = breakout_up & trend_up

    breakdown = close < ind["donchian_exit_low"]
    exits = breakdown

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits