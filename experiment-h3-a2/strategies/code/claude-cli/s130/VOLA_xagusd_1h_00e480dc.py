import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (7, 30, "int"),
    "lookback_pct": (50, 300, "int"),
    "pct_umbral": (10.0, 40.0, "float"),
    "n_canal": (10, 60, "int"),
    "mult_atr": (1.5, 5.0, "float"),
}


def indicators(df, n_atr, lookback_pct, pct_umbral, n_canal, mult_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    lookback_pct = int(lookback_pct)

    def percentile_rank(x):
        if np.isnan(x[-1]):
            return np.nan
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid < x[-1]).sum() / len(valid) * 100.0

    atr_pct_rank = atr.rolling(window=lookback_pct, min_periods=max(5, lookback_pct // 2)).apply(
        percentile_rank, raw=True
    )

    compresion = atr_pct_rank < pct_umbral

    donchian_high = high.rolling(window=n_canal, min_periods=n_canal).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct_rank"] = atr_pct_rank
    out["compresion"] = compresion.astype(float)
    out["donchian_high"] = donchian_high
    out["ruptura"] = (close > donchian_high).astype(float)

    return out


def generate_signals(df, n_atr, lookback_pct, pct_umbral, n_canal, mult_atr):
    ind = indicators(df, n_atr, lookback_pct, pct_umbral, n_canal, mult_atr)
    close = df["close"]

    compresion_prev = ind["compresion"].shift(1).fillna(0).astype(bool)
    ruptura_actual = close > ind["donchian_high"]

    entries = (compresion_prev & ruptura_actual).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price_level = np.nan
    max_since_entry = np.nan
    atr_values = ind["atr"].values
    close_values = close.values
    entries_values = entries.values
    donchian_values = ind["donchian_high"].values

    for i in range(n):
        if not in_position:
            if entries_values[i]:
                in_position = True
                entry_price_level = donchian_values[i]
                max_since_entry = close_values[i]
        else:
            if close_values[i] > max_since_entry:
                max_since_entry = close_values[i]

            atr_i = atr_values[i]
            trailing_stop_hit = (
                not np.isnan(atr_i)
                and close_values[i] < (max_since_entry - mult_atr * atr_i)
            )
            ruptura_fallida = (
                not np.isnan(entry_price_level)
                and close_values[i] < entry_price_level
            )

            if trailing_stop_hit or ruptura_fallida:
                exits.iloc[i] = True
                in_position = False
                entry_price_level = np.nan
                max_since_entry = np.nan

    return entries, exits