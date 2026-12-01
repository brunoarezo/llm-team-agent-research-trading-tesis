import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_atr": (5, 30, "int"),
    "caida_atr": (0.5, 4.0, "float"),
    "pct_tics": (0.50, 0.99, "float"),
    "ventana_tics": (10, 100, "int"),
    "hold_bars": (2, 50, "int"),
}


def indicators(df, ventana_atr, caida_atr, pct_tics, ventana_tics, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / ventana_atr, min_periods=ventana_atr, adjust=False).mean()

    ret = close.pct_change()

    vol_threshold = volume.rolling(ventana_tics, min_periods=ventana_tics).quantile(pct_tics)

    rng = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / rng
    close_position = close_position.fillna(1.0)

    is_sunday = pd.Series(df.index.dayofweek == 6, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret": ret,
            "volume": volume,
            "vol_threshold": vol_threshold,
            "close_position": close_position,
            "is_sunday": is_sunday.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_atr, caida_atr, pct_tics, ventana_tics, hold_bars):
    ind = indicators(df, ventana_atr, caida_atr, pct_tics, ventana_tics, hold_bars)

    high = df["high"]
    close = df["close"]

    capitulacion = ind["ret"] < (-caida_atr * ind["atr"])
    tics_altos = ind["volume"] > ind["vol_threshold"]
    absorbido = ind["close_position"] >= 0.66
    es_domingo = ind["is_sunday"] > 0.5

    signal = capitulacion & tics_altos & absorbido & es_domingo
    signal = signal.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    close_vals = close.values
    high_vals = high.values
    signal_vals = signal.values

    in_position = False
    bars_in_trade = 0
    signal_high = -np.inf

    for i in range(n):
        if not in_position and signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            signal_high = high_vals[i]
            continue

        if in_position:
            bars_in_trade += 1
            if close_vals[i] > signal_high or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                signal_high = -np.inf

    return entries, exits