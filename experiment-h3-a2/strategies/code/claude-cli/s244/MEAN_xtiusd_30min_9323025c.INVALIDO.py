import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "close_pos": (0.3, 0.8, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, drop_atr, vol_mult, close_pos, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range / ATR calculado solo con datos hasta la barra actual (incluida),
    # sin usar información futura.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Media de volumen de las últimas atr_n barras, EXCLUYENDO la barra actual,
    # para que la propia expansión de tics no infle su propia referencia.
    vol_avg = volume.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    # Retorno de la barra actual (open->close, ya cerrada).
    bar_return = (close - open_) / open_

    rng = (high - low)
    close_position = np.where(rng > 0, (close - low) / rng, 0.5)
    close_position = pd.Series(close_position, index=df.index)

    drop_threshold = -drop_atr * (atr / close)
    vol_threshold = vol_mult * vol_avg

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "atr": atr,
            "drop_threshold": drop_threshold,
            "volume": volume,
            "vol_avg": vol_avg,
            "vol_threshold": vol_threshold,
            "close_position": close_position,
            "close_pos_min": pd.Series(close_pos, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_atr, vol_mult, close_pos, atr_n, hold_max):
    ind = indicators(df, drop_atr, vol_mult, close_pos, atr_n, hold_max)

    cond_drop = ind["bar_return"] < ind["drop_threshold"]
    cond_vol = ind["volume"] > ind["vol_threshold"]
    cond_close = ind["close_position"] > close_pos

    raw_signal = (cond_drop & cond_vol & cond_close).fillna(False).to_numpy()

    highs = df["high"].to_numpy()
    closes = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            if closes[i] > signal_high or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                signal_high = np.nan
                bars_held = 0
        else:
            if raw_signal[i]:
                entries[i] = True
                in_position = True
                signal_high = highs[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits