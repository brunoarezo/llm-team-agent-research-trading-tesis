import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.5, 5.0, "float"),
}


def indicators(df, donchian_n, trend_n, atr_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las N barras ANTERIORES (excluye la barra en curso vía shift(1))
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # Media móvil de tendencia sobre el cierre (incluye la barra actual, no futura)
    sma_trend = close.rolling(trend_n).mean()

    # ATR clásico (Wilder simplificado con media móvil simple del True Range)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "sma_trend": sma_trend,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, trend_n, atr_n, atr_mult):
    ind = indicators(df, donchian_n, trend_n, atr_n, atr_mult)
    close = df["close"]
    donchian_high = ind["donchian_high"]
    sma_trend = ind["sma_trend"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_condition = (close > donchian_high) & (close > sma_trend)

    in_position = False
    highest_since_entry = -np.inf

    close_vals = close.values
    donch_vals = donchian_high.values
    sma_vals = sma_trend.values
    atr_vals = atr.values
    cond_vals = entry_condition.values

    entries_arr = np.zeros(len(df), dtype=bool)
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        c = close_vals[i]

        if not in_position:
            if (
                bool(cond_vals[i])
                and not np.isnan(donch_vals[i])
                and not np.isnan(sma_vals[i])
                and not np.isnan(atr_vals[i])
            ):
                entries_arr[i] = True
                in_position = True
                highest_since_entry = c
        else:
            if c > highest_since_entry:
                highest_since_entry = c

            current_atr = atr_vals[i]
            if not np.isnan(current_atr):
                stop_level = highest_since_entry - atr_mult * current_atr
                if c < stop_level:
                    exits_arr[i] = True
                    in_position = False
                    highest_since_entry = -np.inf

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits