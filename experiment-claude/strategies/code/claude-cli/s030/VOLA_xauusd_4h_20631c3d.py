import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 30, "int"),
    "percentile": (15.0, 40.0, "float"),
    "breakout_n": (10, 30, "int"),
    "atr_mult_stop": (1.5, 4.0, "float"),
    "max_bars": (30, 90, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, percentile, breakout_n, atr_mult_stop, max_bars):
    atr_n = int(atr_n)
    breakout_n = int(breakout_n)
    max_bars = int(max_bars)

    tr = _true_range(df)
    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    # Percentil rolling del ATR sobre las últimas 250 barras (solo pasado, sin centrar)
    window = 250
    atr_percentile_rank = atr.rolling(window=window, min_periods=atr_n).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    compression = atr_percentile_rank < percentile

    # Máximo de las últimas B barras, excluyendo la barra actual (evita mirar el futuro)
    prior_high = df["high"].shift(1).rolling(window=breakout_n, min_periods=breakout_n).max()

    breakout = df["close"] > prior_high

    vol_median = df["volume"].shift(1).rolling(window=breakout_n, min_periods=breakout_n).median()
    volume_confirm = df["volume"] > vol_median

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile_rank"] = atr_percentile_rank
    out["compression"] = compression.astype(float)
    out["prior_high"] = prior_high
    out["breakout"] = breakout.astype(float)
    out["volume_median"] = vol_median
    out["volume_confirm"] = volume_confirm.astype(float)
    return out


def generate_signals(df, atr_n, percentile, breakout_n, atr_mult_stop, max_bars):
    ind = indicators(df, atr_n, percentile, breakout_n, atr_mult_stop, max_bars)

    atr = ind["atr"]
    compression = ind["compression"] > 0.5
    breakout = ind["breakout"] > 0.5
    volume_confirm = ind["volume_confirm"] > 0.5

    entries = compression & breakout & volume_confirm
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    atr_vals = atr.values
    entries_vals = entries.values
    max_bars_i = int(max_bars)

    in_position = False
    entry_idx = 0
    running_max = -np.inf

    for i in range(n):
        if in_position:
            if not np.isnan(high[i]):
                running_max = max(running_max, high[i])

            stop_level = running_max - atr_mult_stop * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf

            time_exit = (i - entry_idx) >= max_bars_i
            trail_exit = close[i] < stop_level

            if trail_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                running_max = -np.inf
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            running_max = high[i] if not np.isnan(high[i]) else close[i]

    return entries, exits