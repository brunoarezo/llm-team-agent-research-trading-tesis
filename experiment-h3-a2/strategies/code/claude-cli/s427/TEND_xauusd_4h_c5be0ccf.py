import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_len": (10, 80, "int"),
    "trend_len": (50, 350, "int"),
    "atr_len": (7, 40, "int"),
    "disloc_atr": (0.2, 2.5, "float"),
    "atr_mult": (1.5, 5.0, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, min_periods=atr_len, adjust=False).mean()
    return atr


def indicators(df, donchian_len, trend_len, atr_len, disloc_atr, atr_mult):
    close = df["close"]

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    atr = _atr(df, atr_len)

    # Máximo de cierres de las donchian_len barras ANTERIORES (sin incluir la actual).
    prior_close = close.shift(1)
    donchian_high = prior_close.rolling(donchian_len, min_periods=donchian_len).max()

    dislocation = (close - sma_trend) / atr.replace(0, np.nan)

    breakout = close >= donchian_high
    trend_up = close > sma_trend
    dislocated = dislocation >= disloc_atr

    # Trailing stop: máximo de cierres desde... (se calcula de forma continua como
    # máximo rodante de cierres de las últimas donchian_len barras, igual referencia
    # que el canal) menos atr_mult * ATR, informativo/continuo.
    running_close_max = close.rolling(donchian_len, min_periods=donchian_len).max()
    trailing_stop = running_close_max - atr_mult * atr

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "atr": atr,
            "donchian_high": donchian_high,
            "dislocation": dislocation,
            "trailing_stop": trailing_stop,
            "breakout": breakout.astype(float),
            "trend_up": trend_up.astype(float),
            "dislocated": dislocated.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_len, trend_len, atr_len, disloc_atr, atr_mult):
    close = df["close"]
    ind = indicators(df, donchian_len, trend_len, atr_len, disloc_atr, atr_mult)

    sma_trend = ind["sma_trend"]
    atr = ind["atr"]
    donchian_high = ind["donchian_high"]
    dislocation = ind["dislocation"]

    entry_signal = (
        (close >= donchian_high)
        & (dislocation >= disloc_atr)
        & (close > sma_trend)
    )
    entry_signal = entry_signal.fillna(False)

    # La decisión se toma con la barra ya cerrada; la ejecución real (apertura
    # de la siguiente barra) la gestiona la capa de backtest que consume estas
    # señales booleanas alineadas con el índice de df.
    entries = entry_signal

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    highest_close_since_entry = np.nan

    close_vals = close.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    entries_vals = entries.values

    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > highest_close_since_entry or np.isnan(highest_close_since_entry):
                highest_close_since_entry = close_vals[i]

            trail_stop = highest_close_since_entry - atr_mult * atr_vals[i]

            trail_break = (not np.isnan(trail_stop)) and (close_vals[i] < trail_stop)
            trend_break = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])

            if trail_break or trend_break:
                exits_arr[i] = True
                in_position = False
                highest_close_since_entry = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            highest_close_since_entry = close_vals[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits