import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 60, "int"),
    "vol_n": (10, 40, "int"),
    "vol_ref": (60, 250, "int"),
    "vol_mult": (0.6, 1.2, "float"),
    "exit_vol_mult": (1.2, 2.5, "float"),
}

HOLD_MAX = 180


def indicators(df, trend_n, vol_n, vol_ref, vol_mult, exit_vol_mult):
    close = df["close"]

    sma = close.rolling(trend_n).mean()
    sma_prev = sma.shift(trend_n)

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(vol_n).std()
    vol_median_ref = vol.rolling(vol_ref).median()

    entry_vol_threshold = vol_median_ref * vol_mult
    exit_vol_threshold = vol_median_ref * exit_vol_mult

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["sma_prev"] = sma_prev
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["vol_median_ref"] = vol_median_ref
    out["entry_vol_threshold"] = entry_vol_threshold
    out["exit_vol_threshold"] = exit_vol_threshold

    return out


def generate_signals(df, trend_n, vol_n, vol_ref, vol_mult, exit_vol_mult):
    close = df["close"]
    ind = indicators(df, trend_n, vol_n, vol_ref, vol_mult, exit_vol_mult)

    trend_up = (close > ind["sma"]) & (ind["sma"] > ind["sma_prev"])
    vol_regime_low = ind["vol"] < ind["entry_vol_threshold"]
    close_up = close > close.shift(1)

    valid = (
        ind["sma"].notna()
        & ind["sma_prev"].notna()
        & ind["vol"].notna()
        & ind["entry_vol_threshold"].notna()
    )

    entries = trend_up & vol_regime_low & close_up & valid
    entries = entries.fillna(False)

    trend_broken = close < ind["sma"]
    vol_regime_broken = ind["vol"] > ind["exit_vol_threshold"]

    exits_core = (trend_broken | vol_regime_broken) & valid
    exits_core = exits_core.fillna(False)

    # Salida adicional por tiempo máximo en posición (hold_max barras),
    # calculada barra a barra sin mirar al futuro.
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    exits_core_arr = exits_core.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            if exits_core_arr[i] or bars_held >= HOLD_MAX:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits