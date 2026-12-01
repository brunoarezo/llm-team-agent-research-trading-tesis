import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "caida_bars": (2, 8, "int"),
    "k_atr": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, atr_n, caida_bars, k_atr, hold_max, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    sma_close = close.rolling(atr_n).mean()

    ret_caida = close.pct_change(caida_bars)

    umbral_caida = -k_atr * (atr / close)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_close"] = sma_close
    out["ret_caida"] = ret_caida
    out["umbral_caida"] = umbral_caida
    out["tr"] = tr
    return out


def generate_signals(df, atr_n, caida_bars, k_atr, hold_max, stop_atr):
    ind = indicators(df, atr_n, caida_bars, k_atr, hold_max, stop_atr)
    close = df["close"]

    atr = ind["atr"]
    sma_close = ind["sma_close"]
    ret_caida = ind["ret_caida"]
    umbral_caida = ind["umbral_caida"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    condicion_capitulacion = (ret_caida < umbral_caida) & atr.notna() & ret_caida.notna()

    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    in_position = False

    close_arr = close.values
    sma_arr = sma_close.values
    atr_arr = atr.values
    cond_arr = condicion_capitulacion.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_arr[i]

            salida_media = (not np.isnan(sma_arr[i])) and price > sma_arr[i]
            salida_tiempo = bars_in_trade >= hold_max
            salida_stop = (
                (not np.isnan(entry_price))
                and (not np.isnan(entry_atr))
                and (price - entry_price) < -stop_atr * entry_atr
            )

            if salida_media or salida_tiempo or salida_stop:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if i > 0 and cond_arr[i - 1]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i - 1] if not np.isnan(atr_arr[i - 1]) else atr_arr[i]
            bars_in_trade = 0

    return entries, exits