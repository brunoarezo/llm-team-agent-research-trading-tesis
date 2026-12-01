import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (0, 23, "int"),
    "exit_hour": (0, 23, "int"),
    "trend_len": (20, 300, "int"),
    "drawdown_bars": (3, 30, "int"),
    "max_drop": (1.0, 8.0, "float"),
}


def indicators(df, entry_hour, exit_hour, trend_len, drawdown_bars, max_drop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Media móvil de régimen (solo pasado)
    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    # ATR de referencia, ventana atada a drawdown_bars (ya es un parámetro libre)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(drawdown_bars, min_periods=drawdown_bars).mean()

    # Caída acumulada reciente en unidades de ATR (solo pasado, sin centrar)
    rolling_high = close.rolling(drawdown_bars, min_periods=drawdown_bars).max()
    drop_atr = (rolling_high - close) / atr.replace(0, np.nan)

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Primer tramo de la barra viernes >= entry_hour (borde de subida, no todo el día)
    friday_ready = (weekday == 4) & (hour >= entry_hour)
    entry_window = (friday_ready & ~friday_ready.shift(1, fill_value=False)).astype(float)

    # Primer tramo de la barra lunes >= exit_hour
    monday_ready = (weekday == 0) & (hour >= exit_hour)
    exit_window = (monday_ready & ~monday_ready.shift(1, fill_value=False)).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "drop_atr": drop_atr,
            "entry_window": entry_window,
            "exit_window": exit_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_hour, exit_hour, trend_len, drawdown_bars, max_drop):
    ind = indicators(df, entry_hour, exit_hour, trend_len, drawdown_bars, max_drop)
    close = df["close"]

    regime_ok = close > ind["sma"]
    no_cascade = ind["drop_atr"] <= max_drop
    # Si el ATR/SMA aún no tienen suficiente historia, no se opera
    valid = ind["sma"].notna() & ind["drop_atr"].notna()

    entries = (ind["entry_window"] > 0.5) & regime_ok & no_cascade & valid
    exits = ind["exit_window"] > 0.5

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits