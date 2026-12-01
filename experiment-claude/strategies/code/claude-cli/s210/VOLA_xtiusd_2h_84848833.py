import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_rango": (1.3, 3.0, "float"),
    "cuartil": (0.15, 0.45, "float"),
    "n_trend": (30, 150, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_atr, k_rango, cuartil, n_trend, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_medio = rango.rolling(n_atr, min_periods=n_atr).mean()
    ratio_rango = rango / rango_medio

    pos_close = (close - low) / rango.replace(0, np.nan)

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    bajista = (close < open_).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio"] = rango_medio
    out["ratio_rango"] = ratio_rango
    out["pos_close"] = pos_close
    out["sma_trend"] = sma_trend
    out["bajista"] = bajista
    return out


def generate_signals(df, n_atr, k_rango, cuartil, n_trend, hold_max):
    ind = indicators(df, n_atr, k_rango, cuartil, n_trend, hold_max)
    close = df["close"]
    open_ = df["open"]

    expansion = ind["ratio_rango"] > k_rango
    vela_bajista = close < open_
    cierre_bajo = ind["pos_close"] < cuartil
    estructura_alcista = close > ind["sma_trend"]

    cond_validas = (
        ind["ratio_rango"].notna()
        & ind["sma_trend"].notna()
        & ind["rango"].notna()
        & (ind["rango"] > 0)
    )

    entries = (
        expansion
        & vela_bajista
        & cierre_bajo
        & estructura_alcista
        & cond_validas
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan
    entry_rango = np.nan
    target = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    rango_arr = ind["rango"].to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = close_arr[i] > target
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_close = close_arr[i]
            entry_rango = rango_arr[i]
            target = entry_close + 0.5 * entry_rango

    return entries, exits