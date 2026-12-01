import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (5, 30, "int"),
    "pico_mult": (1.5, 4.0, "float"),
    "contr_mult": (0.3, 1.2, "float"),
    "med_n": (50, 150, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, act_n, pico_mult, contr_mult, med_n, hold_max):
    volume = df["volume"]
    close = df["close"]

    v_mean = volume.rolling(act_n).mean()
    v_max = volume.rolling(act_n).max()
    v_median_long = volume.rolling(med_n).median()
    close_lag = close.shift(act_n)
    sma_act = close.rolling(act_n).mean()

    out = pd.DataFrame(index=df.index)
    out["v_mean"] = v_mean
    out["v_max"] = v_max
    out["v_median_long"] = v_median_long
    out["close_lag"] = close_lag
    out["sma_act"] = sma_act
    out["pico_condicion"] = v_max > (pico_mult * v_median_long)
    out["contraccion_condicion"] = volume < (contr_mult * v_mean)
    out["flujo_vendedor"] = close < close_lag
    return out


def generate_signals(df, act_n, pico_mult, contr_mult, med_n, hold_max):
    ind = indicators(df, act_n, pico_mult, contr_mult, med_n, hold_max)
    close = df["close"]

    entries_raw = (
        ind["pico_condicion"]
        & ind["contraccion_condicion"]
        & ind["flujo_vendedor"]
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries_raw.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = ind["sma_act"].to_numpy()

    entries_out = np.zeros(len(df), dtype=bool)
    exits_out = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            sma_val = sma_arr[i]
            exit_by_sma = (not np.isnan(sma_val)) and (close_arr[i] > sma_val)
            exit_by_hold = bars_in_position >= hold_max
            if exit_by_sma or exit_by_hold:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits