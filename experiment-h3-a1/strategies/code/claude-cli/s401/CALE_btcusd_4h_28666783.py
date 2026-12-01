import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_dow": (0, 2, "int"),
    "exit_dow": (3, 6, "int"),
    "trend_len": (20, 300, "int"),
    "vol_len": (10, 60, "int"),
    "vol_cap": (1.2, 4.0, "float"),
}


def _realized_vol(close, vol_len):
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(vol_len).std()


def indicators(df, entry_dow, exit_dow, trend_len, vol_len, vol_cap):
    close = df["close"]

    sma_trend = close.rolling(trend_len).mean()

    rv = _realized_vol(close, vol_len)
    rv_median = rv.rolling(500, min_periods=vol_len).median()
    vol_ratio = rv / rv_median

    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["realized_vol"] = rv
    out["vol_median_500"] = rv_median
    out["vol_ratio"] = vol_ratio
    out["dow"] = dow
    out["vol_cap_level"] = vol_cap
    return out


def generate_signals(df, entry_dow, exit_dow, trend_len, vol_len, vol_cap):
    close = df["close"]
    ind = indicators(df, entry_dow, exit_dow, trend_len, vol_len, vol_cap)

    dow = ind["dow"]
    sma_trend = ind["sma_trend"]
    vol_ratio = ind["vol_ratio"]

    # Usar solo info de barras cerradas: comparar close actual (barra ya cerrada
    # en el momento de evaluar la señal) contra la SMA calculada hasta esa misma
    # barra. No se usa shift negativo ni información futura.
    trend_ok = close > sma_trend
    vol_ok = vol_ratio <= vol_cap

    entries_raw = (dow == entry_dow) & trend_ok & vol_ok
    exits_raw = (dow == exit_dow) | (close < sma_trend)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    for i in range(len(df)):
        if not in_position:
            if bool(entries_raw.iloc[i]):
                entries.iloc[i] = True
                in_position = True
        else:
            if bool(exits_raw.iloc[i]):
                exits.iloc[i] = True
                in_position = False

    return entries, exits