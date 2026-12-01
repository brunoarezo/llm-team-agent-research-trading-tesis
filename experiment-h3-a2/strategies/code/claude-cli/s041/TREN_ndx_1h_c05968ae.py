import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_fast": (10, 30, "int"),
    "n_slow": (30, 80, "int"),
    "n_struct": (10, 40, "int"),
    "pull_max": (0.5, 3.0, "float"),
    "atr_period": (7, 21, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n_fast, n_slow, n_struct, pull_max, atr_period):
    sma_fast = df["close"].rolling(n_fast, min_periods=n_fast).mean()
    sma_slow = df["close"].rolling(n_slow, min_periods=n_slow).mean()
    atr = _atr(df, atr_period)

    # Máximo estructural de las n_struct barras previas (excluyendo la actual)
    struct_high = df["high"].shift(1).rolling(n_struct, min_periods=n_struct).max()

    # Distancia entre el cierre actual y el máximo estructural, normalizada por ATR
    # (mide cuánto se ha "roto a la baja" el máximo estructural)
    struct_break_dist = (struct_high - df["close"]) / atr

    # Toque somero de la SMA rápida en la barra anterior:
    # low anterior <= sma_fast anterior y close anterior > sma_fast anterior
    prev_low = df["low"].shift(1)
    prev_close = df["close"].shift(1)
    prev_sma_fast = sma_fast.shift(1)
    touched_fast = (prev_low <= prev_sma_fast) & (prev_close > prev_sma_fast)

    trend_up = sma_fast.shift(1) > sma_slow.shift(1)

    out = pd.DataFrame({
        "sma_fast": sma_fast,
        "sma_slow": sma_slow,
        "atr": atr,
        "struct_high": struct_high,
        "struct_break_dist": struct_break_dist,
        "touched_fast": touched_fast.astype(float),
        "trend_up": trend_up.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, n_fast, n_slow, n_struct, pull_max, atr_period):
    ind = indicators(df, n_fast, n_slow, n_struct, pull_max, atr_period)

    trend_up = ind["trend_up"] > 0.5
    touched_fast = ind["touched_fast"] > 0.5
    # el máximo estructural no ha sido perforado a la baja en más de pull_max*ATR
    structure_intact = ind["struct_break_dist"] <= pull_max

    entries = trend_up & touched_fast & structure_intact
    entries = entries.fillna(False)

    close = df["close"]
    exit_trend_break = close < ind["sma_slow"]
    exit_extension = close > (ind["struct_high"] + ind["atr"])

    exits = (exit_trend_break | exit_extension).fillna(False)

    return entries, exits