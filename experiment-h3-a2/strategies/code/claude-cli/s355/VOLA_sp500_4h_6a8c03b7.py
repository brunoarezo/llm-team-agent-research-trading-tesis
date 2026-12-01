import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rv_len": (5, 30, "int"),
    "spike_len": (10, 60, "int"),
    "spike_mult": (1.2, 3.0, "float"),
    "contract_frac": (0.3, 0.9, "float"),
    "ma_len": (20, 100, "int"),
}


def indicators(df, rv_len, spike_len, spike_mult, contract_frac, ma_len):
    rv_len = int(rv_len)
    spike_len = int(spike_len)
    ma_len = int(ma_len)

    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv = log_ret.rolling(rv_len).std()
    rv_median_200 = rv.rolling(200).median()
    spike_thresh = spike_mult * rv_median_200

    recent_max_rv = rv.rolling(spike_len).max()
    had_spike = recent_max_rv > spike_thresh

    contract_level = contract_frac * recent_max_rv
    is_contracted = rv < contract_level

    sma = close.rolling(ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["rv"] = rv
    out["rv_median_200"] = rv_median_200
    out["spike_thresh"] = spike_thresh
    out["recent_max_rv"] = recent_max_rv
    out["had_spike"] = had_spike
    out["contract_level"] = contract_level
    out["is_contracted"] = is_contracted
    out["sma"] = sma
    out["close"] = close

    return out


def generate_signals(df, rv_len, spike_len, spike_mult, contract_frac, ma_len):
    ind = indicators(df, rv_len, spike_len, spike_mult, contract_frac, ma_len)

    close = df["close"]

    entry_cond = (
        ind["had_spike"]
        & ind["is_contracted"]
        & (close > ind["sma"])
    )

    exit_cond = (
        (ind["rv"] > ind["spike_thresh"])
        | (close < ind["sma"])
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max = int(spike_len)  # reutiliza spike_len como límite de barras en posición, ligado al ciclo de contracción
    in_position = False
    bars_in_position = 0

    entry_valid = entry_cond.fillna(False)
    exit_valid = exit_cond.fillna(False)

    for i in range(len(df)):
        if not in_position:
            if entry_valid.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_valid.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits