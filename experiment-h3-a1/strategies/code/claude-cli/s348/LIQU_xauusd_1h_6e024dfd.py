import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ratio_mecha": (0.4, 0.8, "float"),
    "mult_rango": (1.1, 2.5, "float"),
    "lookback": (10, 40, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, ratio_mecha, mult_rango, lookback, hold_max):
    lookback = int(lookback)
    hold_max = int(hold_max)

    rango = df["high"] - df["low"]
    mecha_inferior = np.minimum(df["open"], df["close"]) - df["low"]
    mecha_ratio = mecha_inferior / rango.replace(0, np.nan)
    cuerpo_alto = df["close"] >= (df["low"] + 0.5 * rango)

    min_close_prev = df["close"].shift(1).rolling(window=lookback, min_periods=lookback).min()
    nuevo_extremo = df["low"] < min_close_prev

    rango_medio_prev = rango.shift(1).rolling(window=lookback, min_periods=lookback).mean()
    rango_significativo = rango >= (mult_rango * rango_medio_prev)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mecha_inferior"] = mecha_inferior
    out["mecha_ratio"] = mecha_ratio
    out["cuerpo_alto"] = cuerpo_alto.astype(float)
    out["min_close_prev"] = min_close_prev
    out["nuevo_extremo"] = nuevo_extremo.astype(float)
    out["rango_medio_prev"] = rango_medio_prev
    out["rango_significativo"] = rango_significativo.astype(float)

    return out


def generate_signals(df, ratio_mecha, mult_rango, lookback, hold_max):
    lookback = int(lookback)
    hold_max = int(hold_max)

    ind = indicators(df, ratio_mecha, mult_rango, lookback, hold_max)

    senal_barra = (
        (ind["mecha_ratio"] >= ratio_mecha)
        & (ind["cuerpo_alto"] > 0.5)
        & (ind["nuevo_extremo"] > 0.5)
        & (ind["rango_significativo"] > 0.5)
    ).fillna(False)

    entries = senal_barra.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    bars_in_pos = 0
    target = np.nan
    invalid = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            exit_now = False
            if close[i] >= target:
                exit_now = True
            elif close[i] < invalid:
                exit_now = True
            elif bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                target = np.nan
                invalid = np.nan
                # allow a fresh entry to start the same bar if signaled
                if entries_arr[i]:
                    sig_idx = i - 1
                    target = high[sig_idx]
                    invalid = low[sig_idx]
                    in_position = True
                    bars_in_pos = 0
            continue

        if entries_arr[i]:
            sig_idx = i - 1
            target = high[sig_idx]
            invalid = low[sig_idx]
            in_position = True
            bars_in_pos = 0

    return entries, exits