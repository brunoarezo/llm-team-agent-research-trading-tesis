import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 100, "int"),
    "q": (0.70, 0.97, "float"),
    "mecha_max": (0.10, 0.60, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n, q, mecha_max, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0.0, np.nan)
    wick_ratio = (close - low) / rng

    vol_quantile = volume.rolling(window=n, min_periods=n).quantile(q)

    bearish = (close < open_)
    volume_spike = (volume > vol_quantile)
    lower_third_close = (wick_ratio < mecha_max)

    raw_condition = (volume_spike & bearish & lower_third_close).astype(float)

    out = pd.DataFrame(
        {
            "volume": volume,
            "vol_quantile": vol_quantile,
            "wick_ratio": wick_ratio,
            "bearish": bearish.astype(float),
            "volume_spike": volume_spike.astype(float),
            "raw_condition": raw_condition,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, q, mecha_max, hold_max):
    ind = indicators(df, n, q, mecha_max, hold_max)

    # Señal detectada en la barra ya cerrada t; se desplaza una barra hacia
    # adelante para que la entrada se marque en la barra siguiente (su apertura),
    # tal como pide la idea. shift(1) usa solo información pasada.
    raw_condition = ind["raw_condition"].fillna(0.0).astype(bool)
    entry_trigger = raw_condition.shift(1).fillna(False).to_numpy()

    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    n_bars = len(df)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    hold_max_int = int(round(hold_max))

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if close[i] > entry_high or bars_held >= hold_max_int:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0
                continue  # no reabrir en la misma barra del cierre

        if not in_position and entry_trigger[i]:
            entries[i] = True
            in_position = True
            entry_high = high[i]
            bars_held = 0

    return (
        pd.Series(entries, index=df.index),
        pd.Series(exits, index=df.index),
    )