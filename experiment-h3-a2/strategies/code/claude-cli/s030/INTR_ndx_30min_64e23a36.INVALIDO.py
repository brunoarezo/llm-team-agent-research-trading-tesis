import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_umbral": (0.2, 3.0, "float"),
    "avance_atr": (0.2, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def _compute(df, n_atr, k_umbral, avance_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bar_move = open_ - close  # positivo si la barra es bajista
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    hour = df.index.hour
    minute = df.index.minute
    is_first_bar = pd.Series((hour == 9) & (minute == 30), index=df.index)
    is_entry_slot = pd.Series((hour == 10) & (minute == 0), index=df.index)
    is_close_bar = pd.Series((hour == 15) & (minute == 30), index=df.index)

    weak_first_bar = (
        is_first_bar
        & (bar_move > k_umbral * atr)
        & (close_position <= 0.5)
    ).fillna(False)

    entry_ready = weak_first_bar.shift(1).fillna(False)
    entries = (entry_ready & is_entry_slot).fillna(False)

    day = pd.Series(df.index.date, index=df.index)
    entry_cum = entries.astype(int).groupby(day).cumsum()
    in_trade = entry_cum >= 1

    entry_price_raw = open_.where(entries)
    entry_price = entry_price_raw.groupby(day).ffill()

    atr_entry_raw = atr.where(entries)
    atr_entry = atr_entry_raw.groupby(day).ffill()

    bars_since_entry = in_trade.astype(int).groupby(day).cumsum()

    avance = close - entry_price

    return {
        "atr": atr,
        "bar_move": bar_move,
        "close_position": close_position,
        "weak_first_bar": weak_first_bar,
        "entries": entries,
        "in_trade": in_trade,
        "entry_price": entry_price,
        "atr_entry": atr_entry,
        "bars_since_entry": bars_since_entry,
        "avance": avance,
        "is_close_bar": is_close_bar,
    }


def indicators(df, n_atr, k_umbral, avance_atr, hold_bars):
    c = _compute(df, n_atr, k_umbral, avance_atr, hold_bars)
    out = pd.DataFrame(
        {
            "atr": c["atr"],
            "bar_move": c["bar_move"],
            "close_position": c["close_position"],
            "entry_price": c["entry_price"],
            "atr_entry": c["atr_entry"],
            "bars_since_entry": c["bars_since_entry"].astype(float),
            "avance": c["avance"],
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_umbral, avance_atr, hold_bars):
    c = _compute(df, n_atr, k_umbral, avance_atr, hold_bars)

    in_trade = c["in_trade"]
    bars_since_entry = c["bars_since_entry"]
    avance = c["avance"]
    atr_entry = c["atr_entry"]

    exit_avance = (
        in_trade
        & (bars_since_entry > hold_bars)
        & (avance > avance_atr * atr_entry)
    )
    exit_close = in_trade & c["is_close_bar"]

    entries = c["entries"].fillna(False).astype(bool)
    exits = (exit_avance | exit_close).fillna(False).astype(bool)

    return entries, exits