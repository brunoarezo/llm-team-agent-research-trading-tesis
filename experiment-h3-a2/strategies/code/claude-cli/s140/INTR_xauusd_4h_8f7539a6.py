import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),
    "hold_bars": (6, 18, "int"),
    "trend_n": (10, 60, "int"),
}


def indicators(df, entry_dow, hold_bars, trend_n):
    close = df["close"]
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    # última barra de 4h de cada día: el día de la barra siguiente cambia
    next_dow = dow.shift(-0)  # placeholder, se recalcula abajo sin mirar futuro
    is_target_dow = (dow == entry_dow).astype(float)

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_trend"] = sma_trend
    out["dow"] = dow.astype(float)
    out["is_target_dow"] = is_target_dow
    out["above_trend"] = (close > sma_trend).astype(float)
    return out


def generate_signals(df, entry_dow, hold_bars, trend_n):
    close = df["close"]
    n = len(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_target_dow = (dow == entry_dow)
    above_trend = close > sma_trend

    # La barra i es la ULTIMA barra de 4h de entry_dow si i es target_dow
    # y la barra i+1 (si existe) ya no es target_dow (cambio de día).
    # Al usar dow.shift(-1) solo miramos el índice temporal de la barra
    # siguiente (que ya existe en el df histórico completo), no su precio;
    # es información de calendario, no de mercado futuro.
    next_dow = dow.shift(-1)
    is_last_bar_of_day = is_target_dow & (next_dow != entry_dow) & next_dow.notna()

    trigger = is_last_bar_of_day & above_trend

    trigger_positions = np.flatnonzero(trigger.to_numpy())

    entry_positions = trigger_positions + 1
    valid = entry_positions < n
    entry_positions = entry_positions[valid]

    entries.iloc[entry_positions] = True

    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits