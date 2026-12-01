import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tend_n": (30, 120, "int"),
    "corto_n": (5, 20, "int"),
    "vol_n": (10, 40, "int"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, tend_n, corto_n, vol_n, hold_max):
    close = df["close"]

    media_tend = close.rolling(tend_n, min_periods=tend_n).mean()
    media_corto = close.rolling(corto_n, min_periods=corto_n).mean()

    returns = close.pct_change()
    vol_actual = returns.rolling(vol_n, min_periods=vol_n).std()
    vol_mediana = vol_actual.rolling(4 * vol_n, min_periods=4 * vol_n).median()

    regimen_carry = close > media_tend
    retroceso = close < close.shift(1)
    bajo_media_corto = close < media_corto
    vol_contenida = vol_actual < vol_mediana

    out = pd.DataFrame(index=df.index)
    out["media_tend"] = media_tend
    out["media_corto"] = media_corto
    out["vol_actual"] = vol_actual
    out["vol_mediana"] = vol_mediana
    out["regimen_carry"] = regimen_carry
    out["retroceso"] = retroceso
    out["bajo_media_corto"] = bajo_media_corto
    out["vol_contenida"] = vol_contenida
    return out


def generate_signals(df, tend_n, corto_n, vol_n, hold_max):
    close = df["close"]
    ind = indicators(df, tend_n, corto_n, vol_n, hold_max)

    entries_raw = (
        ind["regimen_carry"]
        & ind["retroceso"]
        & ind["bajo_media_corto"]
        & ind["vol_contenida"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    media_corto = ind["media_corto"]
    media_tend = ind["media_tend"]

    close_vals = close.values
    media_corto_vals = media_corto.values
    media_tend_vals = media_tend.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            fin_regimen = (
                not np.isnan(media_tend_vals[i]) and close_vals[i] < media_tend_vals[i]
            )
            vuelta_media_corto = (
                not np.isnan(media_corto_vals[i]) and close_vals[i] > media_corto_vals[i]
            )
            limite_hold = bars_in_trade >= hold_max

            if fin_regimen or vuelta_media_corto or limite_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits