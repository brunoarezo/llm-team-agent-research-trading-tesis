import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (10, 60, "int"),
    "mult_rango": (1.3, 3.0, "float"),
    "ma_len": (20, 100, "int"),
    "hold_bars": (3, 20, "int"),
    "recup_frac": (0.45, 0.75, "float"),
}


def indicators(df, atr_len, mult_rango, ma_len, hold_bars, recup_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    rango_medio = rango.rolling(atr_len, min_periods=atr_len).mean()
    rango_medio_prev = rango_medio.shift(1)

    rango_ratio = rango / rango_medio_prev

    denom = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / denom

    ma_close = close.rolling(ma_len, min_periods=ma_len).mean()

    rango_medio_3 = rango.rolling(3, min_periods=3).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_medio_prev"] = rango_medio_prev
    out["rango_ratio"] = rango_ratio
    out["pos_cierre"] = pos_cierre
    out["ma_close"] = ma_close
    out["rango_medio_3"] = rango_medio_3
    out["recup_frac"] = recup_frac
    return out


def generate_signals(df, atr_len, mult_rango, ma_len, hold_bars, recup_frac):
    ind = indicators(df, atr_len, mult_rango, ma_len, hold_bars, recup_frac)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    barra_extrema = (
        (ind["rango_ratio"] > mult_rango)
        & (ind["pos_cierre"] > recup_frac)
        & (close < ind["ma_close"])
    )

    # Entrada en la barra siguiente al cierre de la barra extrema
    entries = barra_extrema.shift(1).fillna(False)
    entries = entries & ind["rango_medio_prev"].notna() & ind["ma_close"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    extreme_low = low.where(barra_extrema).shift(1).ffill()

    in_pos = False
    bars_in_pos = 0
    stop_low = np.nan

    rango_medio_3_arr = ind["rango_medio_3"].to_numpy()
    rango_medio_prev_arr = ind["rango_medio_prev"].to_numpy()
    close_arr = close.to_numpy()
    entries_arr = entries.to_numpy()
    extreme_low_arr = extreme_low.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            normaliz = (
                not np.isnan(rango_medio_3_arr[i])
                and not np.isnan(rango_medio_prev_arr[i])
                and rango_medio_3_arr[i] < rango_medio_prev_arr[i]
            )
            stop_hit = (not np.isnan(stop_low)) and (close_arr[i] < stop_low)
            time_exit = bars_in_pos >= hold_bars

            if normaliz or stop_hit or time_exit:
                exits_arr[i] = True
                in_pos = False
                bars_in_pos = 0
                stop_low = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in_pos = 0
            stop_low = extreme_low_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits