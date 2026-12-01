import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hour": (8, 20, "int"),
    "mom_mult": (0.05, 1.5, "float"),
    "atr_len": (5, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, entry_hour, mom_mult, atr_len, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # True range / ATR, solo con datos hasta la barra actual (causal).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    # Apertura de la primera barra del día de negociación (ya conocida en
    # cuanto ocurre esa barra, no hay fuga hacia barras anteriores del día).
    day = df.index.normalize()
    day_open = open_.groupby(day).transform("first")

    day_return = close - day_open
    atr_safe = atr.replace(0, np.nan)
    momentum = day_return / atr_safe

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["atr"] = atr
    out["day_return"] = day_return
    out["momentum"] = momentum
    return out


def generate_signals(df, entry_hour, mom_mult, atr_len, hold_bars):
    ind = indicators(df, entry_hour, mom_mult, atr_len, hold_bars)
    momentum = ind["momentum"]
    atr = ind["atr"]

    hour = df.index.hour

    # Entrada: solo en la barra cuya hora de inicio coincide con entry_hour,
    # y solo si el momentum acumulado del día (normalizado por ATR) supera
    # el umbral. Esto ya garantiza como máximo una entrada por día, porque
    # cada día de barras de 2h tiene a lo sumo una barra que empieza en
    # entry_hour.
    entries = (hour == entry_hour) & atr.notna() & (atr > 0) & momentum.notna() & (momentum > mom_mult)
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada, con tope
    # en la última barra de ese mismo día de negociación.
    day = df.index.normalize()
    pos = pd.Series(np.arange(len(df)), index=df.index)
    last_pos_of_day = pos.groupby(day).transform("max")

    exits = pd.Series(False, index=df.index)

    entry_positions = pos[entries].to_numpy()
    if entry_positions.size > 0:
        last_pos_for_entries = last_pos_of_day[entries].to_numpy()
        exit_positions = np.minimum(entry_positions + hold_bars, last_pos_for_entries)
        exit_positions = np.unique(exit_positions)
        exits.iloc[exit_positions] = True

    return entries, exits