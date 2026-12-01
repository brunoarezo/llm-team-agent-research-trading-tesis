import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 60, "int"),
    "ch_len": (10, 60, "int"),
    "pullback_frac": (0.1, 0.5, "float"),
    "exit_extra": (0.1, 0.6, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, trend_len, ch_len, pullback_frac, exit_extra, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    ch_high = high.rolling(ch_len, min_periods=ch_len).max()
    ch_low = low.rolling(ch_len, min_periods=ch_len).min()
    ch_range = ch_high - ch_low

    pullback_level = ch_low + pullback_frac * ch_range
    # El nivel de salida se define SIEMPRE por encima del nivel de pullback,
    # como una fraccion del tramo restante hasta el techo del canal. Esto
    # garantiza exit_level > pullback_level por construccion, evitando que
    # ambos parametros se contradigan y bloqueen la señal.
    exit_level = pullback_level + exit_extra * (ch_high - pullback_level)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "ch_high": ch_high,
            "ch_low": ch_low,
            "ch_range": ch_range,
            "pullback_level": pullback_level,
            "exit_level": exit_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, ch_len, pullback_frac, exit_extra, hold_max):
    close = df["close"]
    ind = indicators(df, trend_len, ch_len, pullback_frac, exit_extra, hold_max)

    # Todas las condiciones se evalúan sobre la barra PREVIA ya cerrada
    # (shift(1)) para no usar información futura ni la propia barra actual
    # en la decisión.
    prev_close = close.shift(1)
    prev_sma = ind["sma_trend"].shift(1)
    prev_pullback_level = ind["pullback_level"].shift(1)
    prev_exit_level = ind["exit_level"].shift(1)

    trend_up = prev_close > prev_sma
    shallow_pullback = prev_close <= prev_pullback_level
    raw_entry = (trend_up & shallow_pullback).fillna(False)

    recovered = prev_close >= prev_exit_level
    trend_broken = prev_close < prev_sma
    raw_exit_signal = (recovered | trend_broken).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_exit_signal.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if raw_exit_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits