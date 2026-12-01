import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "slope_lag": (3, 20, "int"),
    "mom_len": (5, 40, "int"),
    "exit_len": (5, 30, "int"),
}


def indicators(df, ma_len, slope_lag, mom_len, exit_len):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(window=ma_len, min_periods=ma_len).mean()
    sma_lag = sma.shift(slope_lag)
    slope = sma - sma_lag

    momentum = close.pct_change(mom_len)

    # Canal de Donchian inferior calculado con barras PREVIAS (excluye la barra actual)
    donchian_low = low.rolling(window=exit_len, min_periods=exit_len).min().shift(1)

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_lag": sma_lag,
            "slope": slope,
            "momentum": momentum,
            "donchian_low": donchian_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_len, slope_lag, mom_len, exit_len):
    ind = indicators(df, ma_len, slope_lag, mom_len, exit_len)
    close = df["close"]

    cond_above_sma = close > ind["sma"]
    cond_slope_up = ind["slope"] > 0
    cond_momentum_up = ind["momentum"] > 0

    entries = (cond_above_sma & cond_slope_up & cond_momentum_up).fillna(False)

    exit_below_sma = close < ind["sma"]
    exit_below_channel = close < ind["donchian_low"]

    exits = (exit_below_sma | exit_below_channel).fillna(False)

    return entries, exits