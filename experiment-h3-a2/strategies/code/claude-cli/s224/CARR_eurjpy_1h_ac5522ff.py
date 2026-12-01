import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (10, 60, "int"),
    "rango_mult": (1.0, 4.0, "float"),
    "hold_bars": (5, 20, "int"),
    "hora_entrada": (14, 23, "int"),
}


def indicators(df, tendencia_n, rango_mult, hold_bars, hora_entrada):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma = close.rolling(window=tendencia_n, min_periods=tendencia_n).mean()
    trend_ma_prev = trend_ma.shift(tendencia_n)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    bar_range = high - low

    hour = pd.Series(df.index.hour, index=df.index)
    is_session_close = (hour == hora_entrada).astype(float)

    structure_up = ((close > trend_ma) & (trend_ma > trend_ma_prev)).astype(float)
    range_ok = (bar_range <= (rango_mult * atr20)).astype(float)

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "trend_ma_prev": trend_ma_prev,
            "atr20": atr20,
            "bar_range": bar_range,
            "is_session_close": is_session_close,
            "structure_up": structure_up,
            "range_ok": range_ok,
        },
        index=df.index,
    )

    return out


def generate_signals(df, tendencia_n, rango_mult, hold_bars, hora_entrada):
    ind = indicators(df, tendencia_n, rango_mult, hold_bars, hora_entrada)

    close = df["close"]
    trend_ma = ind["trend_ma"]
    trend_ma_prev = ind["trend_ma_prev"]
    bar_range = ind["bar_range"]
    atr20 = ind["atr20"]

    hour = pd.Series(df.index.hour, index=df.index)
    is_session_close = hour == hora_entrada

    structure_up = (close > trend_ma) & (trend_ma > trend_ma_prev)
    range_ok = bar_range <= (rango_mult * atr20)

    entries = (is_session_close & structure_up & range_ok).fillna(False)

    exit_scheduled = entries.shift(hold_bars, fill_value=False)
    exit_trend_break = (close < trend_ma).fillna(False)

    exits = exit_scheduled | exit_trend_break

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits