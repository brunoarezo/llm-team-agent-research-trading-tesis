import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "lookback": (60, 400, "int"),
    "pct_umbral": (10.0, 40.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_rango, lookback, pct_umbral, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rolling_high = high.rolling(n_rango, min_periods=n_rango).max()
    rolling_low = low.rolling(n_rango, min_periods=n_rango).min()
    rango_n = (rolling_high - rolling_low) / close

    umbral_pct = rango_n.rolling(lookback, min_periods=lookback).apply(
        lambda x: np.percentile(x, pct_umbral), raw=True
    )
    mediana_lb = rango_n.rolling(lookback, min_periods=lookback).median()
    media_rango = rango_n.rolling(n_rango, min_periods=n_rango).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["umbral_pct"] = umbral_pct
    out["mediana_lb"] = mediana_lb
    out["media_rango"] = media_rango
    out["close"] = close
    return out


def generate_signals(df, n_rango, lookback, pct_umbral, hold_max):
    ind = indicators(df, n_rango, lookback, pct_umbral, hold_max)

    rango_n = ind["rango_n"]
    umbral_pct = ind["umbral_pct"]
    mediana_lb = ind["mediana_lb"]
    media_rango = ind["media_rango"]
    close = ind["close"]

    valid = rango_n.notna() & umbral_pct.notna() & mediana_lb.notna() & media_rango.notna()

    entries = valid & (rango_n < umbral_pct) & (close > media_rango)

    expansion_exit = valid & (rango_n > mediana_lb)

    entries = entries.fillna(False)
    expansion_exit = expansion_exit.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    expansion_exit_arr = expansion_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if expansion_exit_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        elif entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits