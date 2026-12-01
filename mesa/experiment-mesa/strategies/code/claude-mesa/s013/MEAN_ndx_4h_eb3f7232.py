import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_imp": (20, 160, "int"),
    "m_imp": (1.3, 3.0, "float"),
    "hold": (2, 6, "int"),
}


def _broker_hour(df):
    return df.index.hour


def indicators(df, w_imp, m_imp, hold):
    high = df["high"]
    low = df["low"]
    volume = df["volume"].replace(0, np.nan)

    impacto = (high - low) / volume

    hour = pd.Series(_broker_hour(df), index=df.index)

    med_t = pd.Series(np.nan, index=df.index)

    for h in hour.unique():
        mask = hour == h
        serie_h = impacto[mask]
        # mediana de las ultimas w_imp observaciones de la MISMA hora,
        # excluyendo la barra actual (shift(1) antes de rolling, sin look-ahead)
        med_h = serie_h.shift(1).rolling(window=w_imp, min_periods=max(5, w_imp // 4)).median()
        med_t.loc[mask] = med_h

    ratio = impacto / med_t

    out = pd.DataFrame(index=df.index)
    out["impacto"] = impacto
    out["med_t"] = med_t
    out["ratio"] = ratio
    out["hour"] = hour
    return out


def generate_signals(df, w_imp, m_imp, hold):
    ind = indicators(df, w_imp, m_imp, hold)

    close = df["close"]
    open_ = df["open"]
    hour = ind["hour"]

    entry_hours = hour.isin([12, 16, 20])
    operable_hours = hour.isin([12, 16, 20])

    cond_impacto = ind["ratio"] >= m_imp
    cond_bajista = close < open_

    raw_entry = entry_hours & cond_impacto & cond_bajista & ind["ratio"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    operable_arr = operable_hours.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if bars_since_entry >= hold and operable_arr[i]:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits