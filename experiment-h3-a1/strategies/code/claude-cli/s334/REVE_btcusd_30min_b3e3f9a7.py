import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_sma": (24, 96, "int"),
    "k_ext": (1.0, 3.5, "float"),
    "m_regime": (240, 720, "int"),
    "hold_bars": (8, 36, "int"),
    "stop_k": (2.0, 4.5, "float"),
}


def _weekend_mask(index):
    # Ventana de baja liquidez: desde el viernes (dayofweek=4) hasta el
    # domingo (dayofweek=6) inclusive. Solo usa la fecha/hora de la propia
    # barra (información contemporánea, no futura).
    dow = index.dayofweek
    return (dow == 4) | (dow == 5) | (dow == 6)


def indicators(df, n_sma, k_ext, m_regime, hold_bars, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_n = close.rolling(window=n_sma, min_periods=n_sma).mean()
    sma_m = close.rolling(window=m_regime, min_periods=m_regime).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    ext = (close - sma_n) / atr.replace(0, np.nan)

    low_liq = pd.Series(_weekend_mask(df.index), index=df.index)

    out = pd.DataFrame(
        {
            "sma_n": sma_n,
            "sma_m": sma_m,
            "atr": atr,
            "extension": ext,
            "low_liquidity": low_liq,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sma, k_ext, m_regime, hold_bars, stop_k):
    ind = indicators(df, n_sma, k_ext, m_regime, hold_bars, stop_k)

    close = df["close"]
    sma_n = ind["sma_n"]
    sma_m = ind["sma_m"]
    atr = ind["atr"]
    ext = ind["extension"]
    low_liq = ind["low_liquidity"]

    valid = sma_n.notna() & sma_m.notna() & atr.notna() & ext.notna() & (atr > 0)

    overextended = ext <= -k_ext
    regime_up = close > sma_m

    entry_condition = valid & low_liq & overextended & regime_up

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_sma_n = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    close_vals = close.values
    sma_n_vals = sma_n.values
    atr_vals = atr.values
    entry_cond_vals = entry_condition.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_vals[i]

            recovered = (not np.isnan(entry_sma_n)) and price >= entry_sma_n
            time_stop = bars_in_trade >= hold_bars
            emergency_stop = (not np.isnan(entry_atr)) and (
                price <= entry_price - stop_k * entry_atr
            )

            if recovered or time_stop or emergency_stop:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_sma_n = np.nan
                entry_atr = np.nan
                bars_in_trade = 0

        if (not in_position) and i > 0 and entry_cond_vals[i - 1]:
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_sma_n = sma_n_vals[i - 1]
            entry_atr = atr_vals[i - 1]
            bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits