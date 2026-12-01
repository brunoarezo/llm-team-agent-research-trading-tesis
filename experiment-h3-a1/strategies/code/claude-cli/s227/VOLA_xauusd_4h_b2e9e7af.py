import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tr_mult": (1.2, 3.5, "float"),
    "atr_n": (5, 30, "int"),
    "close_pos": (0.15, 0.5, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, tr_mult, atr_n, close_pos, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # Media del true range de las atr_n barras PREVIAS (excluye la barra actual,
    # es decir se usan solo barras ya cerradas antes de esta).
    atr_avg = true_range.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    expansion_ratio = true_range / atr_avg

    rng = high - low
    close_position = (close - low) / rng.replace(0, np.nan)

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_avg"] = atr_avg
    out["expansion_ratio"] = expansion_ratio
    out["close_position"] = close_position
    out["ma"] = ma
    return out


def generate_signals(df, tr_mult, atr_n, close_pos, ma_n, hold_bars):
    ind = indicators(df, tr_mult, atr_n, close_pos, ma_n, hold_bars)

    capitulation = (
        (ind["expansion_ratio"] > tr_mult)
        & (ind["close_position"] < close_pos)
        & (df["close"] < ind["ma"])
    )
    capitulation = capitulation.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_vals = df["high"].values
    close_vals = df["close"].values
    cap_vals = capitulation.values

    in_position = False
    bars_in_trade = 0
    entry_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target_hit = close_vals[i] > entry_high
            time_hit = bars_in_trade >= hold_bars
            if target_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_high = np.nan
                # Tras cerrar en esta misma barra, puede surgir una nueva capitulación.
                if cap_vals[i]:
                    entries.iloc[i] = True
                    in_position = True
                    bars_in_trade = 0
                    entry_high = high_vals[i]
            continue

        if cap_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_high = high_vals[i]

    return entries, exits