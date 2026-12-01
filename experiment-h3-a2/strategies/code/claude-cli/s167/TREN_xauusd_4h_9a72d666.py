import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 120, "int"),
    "trend_n": (20, 200, "int"),
    "exit_n": (5, 40, "int"),
    "max_hold": (10, 200, "int"),
}


def indicators(df, donchian_n, trend_n, exit_n, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian largo para la entrada: máximo de las N barras
    # PREVIAS (excluye la barra actual mediante shift(1)).
    donchian_high = high.rolling(window=donchian_n, min_periods=donchian_n).max().shift(1)

    # Canal de Donchian corto para la salida: mínimo de las M barras
    # previas (excluye la barra actual mediante shift(1)).
    donchian_low_exit = low.rolling(window=exit_n, min_periods=exit_n).min().shift(1)

    # Filtro de tendencia: media móvil simple, calculada hasta la barra actual.
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Cruce alcista bruto: el cierre supera el canal alto, habiendo estado
    # por debajo (o igual) en la barra anterior. Todo referido a valores ya
    # conocidos en cada instante (sin datos futuros).
    above_channel = close > donchian_high
    raw_cross_up = above_channel & (~above_channel.shift(1).fillna(False))

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high
    out["donchian_low_exit"] = donchian_low_exit
    out["sma_trend"] = sma_trend
    out["raw_cross_up"] = raw_cross_up.astype(bool)
    out["max_hold"] = max_hold
    return out


def generate_signals(df, donchian_n, trend_n, exit_n, max_hold):
    close = df["close"]
    ind = indicators(df, donchian_n, trend_n, exit_n, max_hold)

    # Condición de confirmación: ruptura del canal largo + filtro de tendencia.
    confirmed = ind["raw_cross_up"] & (close > ind["sma_trend"])

    # La entrada se ejecuta en la barra SIGUIENTE a la confirmación.
    entry_signal = confirmed.shift(1).fillna(False).astype(bool)

    # Ruptura del canal corto opuesto (salida por estructura), usando solo
    # datos previos a la barra actual.
    exit_break = (close < ind["donchian_low_exit"]).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_signal.values
    exit_break_vals = exit_break.values

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_break_vals[i] or bars_held >= max_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits