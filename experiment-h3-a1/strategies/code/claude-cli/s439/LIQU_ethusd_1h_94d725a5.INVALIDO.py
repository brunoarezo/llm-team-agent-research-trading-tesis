import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drawdown_min": (0.01, 0.05, "float"),
    "lookback_barras": (12, 48, "int"),
    "act_mult": (1.0, 2.0, "float"),
    "salida_hora": (9, 17, "int"),
}


def indicators(df, drawdown_min, lookback_barras, act_mult, salida_hora):
    close = df["close"]
    volume = df["volume"]

    lookback_barras = int(lookback_barras)

    rolling_max_close = close.rolling(lookback_barras, min_periods=lookback_barras).max()
    drawdown = (rolling_max_close - close) / rolling_max_close

    rolling_median_vol = volume.rolling(lookback_barras, min_periods=lookback_barras).median()
    vol_ratio = volume / rolling_median_vol

    dow = df.index.dayofweek  # 5=sábado, 6=domingo
    is_weekend = pd.Series((dow == 5) | (dow == 6), index=df.index)

    hour = df.index.hour
    is_monday = pd.Series(dow == 0, index=df.index)
    is_monday_exit_time = is_monday & (pd.Series(hour, index=df.index) >= salida_hora)

    out = pd.DataFrame(index=df.index)
    out["drawdown"] = drawdown
    out["vol_ratio"] = vol_ratio
    out["is_weekend"] = is_weekend
    out["is_monday_exit_time"] = is_monday_exit_time
    return out


def generate_signals(df, drawdown_min, lookback_barras, act_mult, salida_hora):
    ind = indicators(df, drawdown_min, lookback_barras, act_mult, salida_hora)

    entries = (
        ind["is_weekend"]
        & (ind["drawdown"] >= drawdown_min)
        & (ind["vol_ratio"] >= act_mult)
    ).fillna(False)

    exits = ind["is_monday_exit_time"].fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits