import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_n": (3, 12, "int"),
    "atr_n": (10, 40, "int"),
    "atr_mult": (1.5, 5.0, "float"),
    "exit_n": (5, 30, "int"),
    "max_hold": (10, 80, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n).mean()


def indicators(df, drop_n, atr_n, atr_mult, exit_n, max_hold):
    close = df["close"]

    atr = _atr(df, atr_n)
    # ATR calculado hasta la barra anterior al tramo de caída
    atr_ref = atr.shift(drop_n)

    # retorno acumulado de las ultimas drop_n barras cerradas (excluye la actual)
    close_prev = close.shift(1)
    cum_return = close_prev / close_prev.shift(drop_n) - 1.0

    # minimo de las drop_n barras previas al tramo de caida (excluye la actual)
    prior_low = close_prev.rolling(drop_n).min()

    drop_in_atr = -cum_return * close_prev / atr_ref.replace(0, np.nan)

    sma_exit = close.rolling(exit_n).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["cum_return"] = cum_return
    out["prior_low"] = prior_low
    out["drop_in_atr"] = drop_in_atr
    out["sma_exit"] = sma_exit
    out["atr_mult_threshold"] = atr_mult
    return out


def generate_signals(df, drop_n, atr_n, atr_mult, exit_n, max_hold):
    ind = indicators(df, drop_n, atr_n, atr_mult, exit_n, max_hold)
    close = df["close"]

    cond_return_negative = ind["cum_return"] < 0
    cond_extreme_drop = ind["drop_in_atr"] > atr_mult
    cond_below_prior_low = close < ind["prior_low"]

    entries = cond_return_negative & cond_extreme_drop & cond_below_prior_low
    entries = entries.fillna(False)

    recovered = close > ind["sma_exit"]
    recovered = recovered.fillna(False)

    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0
    entries_arr = entries.to_numpy()
    recovered_arr = recovered.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            if recovered_arr[i] or bars_in_position >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits