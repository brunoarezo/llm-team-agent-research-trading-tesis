import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 100, "int"),      # ventana para el percentil de volumen
    "vol_pct": (0.80, 0.98, "float"),  # percentil de volumen que define "impulso extremo"
    "ret_atr": (0.3, 2.0, "float"),    # caída mínima de la barra, en múltiplos de ATR
    "atr_period": (5, 30, "int"),      # periodo del ATR
    "hold_bars": (2, 20, "int"),       # barras máximas en la posición
}


def indicators(df, lookback, vol_pct, ret_atr, atr_period, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Umbral de volumen: percentil `vol_pct` calculado SOLO con las `lookback`
    # barras anteriores (shift(1) evita incluir la barra actual en su propio umbral).
    vol_threshold = (
        volume.shift(1)
        .rolling(window=lookback, min_periods=lookback)
        .quantile(vol_pct)
    )

    price_change = close - open_

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_threshold"] = vol_threshold
    out["price_change"] = price_change
    out["close_pos_in_range"] = close_pos_in_range
    out["volume"] = volume
    return out


def generate_signals(df, lookback, vol_pct, ret_atr, atr_period, hold_bars):
    ind = indicators(df, lookback, vol_pct, ret_atr, atr_period, hold_bars)
    high = df["high"]

    cond_volume = ind["volume"] > ind["vol_threshold"]
    cond_return = ind["price_change"] < (-ret_atr * ind["atr"])
    cond_close_low = ind["close_pos_in_range"] <= (1.0 / 3.0)

    signal = (cond_volume & cond_return & cond_close_low).fillna(False).to_numpy()
    high_values = high.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    signal_high = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars or high_values[i] > signal_high:
                exits[i] = True
                in_position = False
                bars_held = 0
                signal_high = np.nan
        else:
            if signal[i] and i + 1 < n:
                entries[i + 1] = True
                in_position = True
                bars_held = 0
                signal_high = high_values[i]

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits