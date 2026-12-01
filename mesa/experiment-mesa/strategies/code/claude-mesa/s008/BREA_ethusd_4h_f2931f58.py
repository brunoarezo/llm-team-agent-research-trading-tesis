import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (10, 45, "int"),
    "k_ad": (0.1, 1.5, "float"),
    "tp_mult": (1.0, 4.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def indicators(df, w, k_ad, tp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    atr14 = _atr14(df)

    rng = high - low
    denom = np.maximum(rng, atr14 / 10.0)

    term = volume * (2.0 * close - high - low) / denom
    # Antes de que ATR14 exista (primeras 13 barras) no hay guarda valida:
    # se trata como contribucion nula, nunca como NaN propagado hacia adelante.
    term = term.fillna(0.0)

    ad = term.cumsum()
    dad = ad.diff()

    hour = pd.Series(df.index.hour, index=df.index)
    operable = hour != 0

    ad_sub = ad[operable]
    dad_sub = dad[operable]
    high_sub = high[operable]

    ad_max_prev_sub = ad_sub.rolling(w, min_periods=w).max().shift(1)
    sd_w_sub = dad_sub.rolling(w, min_periods=w).std().shift(1)
    hi_prev_sub = high_sub.rolling(w, min_periods=w).max().shift(1)

    ad_max_prev = ad_max_prev_sub.reindex(df.index)
    sd_w = sd_w_sub.reindex(df.index)
    hi_prev = hi_prev_sub.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["ad"] = ad
    out["dad"] = dad
    out["atr14"] = atr14
    out["ad_max_prev"] = ad_max_prev
    out["sd_w"] = sd_w
    out["hi_prev"] = hi_prev
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, w, k_ad, tp_mult, hold_max):
    ind = indicators(df, w, k_ad, tp_mult, hold_max)

    close = df["close"]
    close_prev = close.shift(1)

    operable = ind["operable"] == 1.0

    raw_entry_cond = (
        operable
        & (ind["ad"] >= ind["ad_max_prev"] + k_ad * ind["sd_w"])
        & (close < ind["hi_prev"])
        & (close > close_prev)
        & (ind["sd_w"] > 0)
    ).fillna(False)

    atr14 = ind["atr14"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_arr = raw_entry_cond.to_numpy()
    operable_arr = operable.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    hold_count = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i] and not np.isnan(atr_arr[i]):
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                hold_count = 0
        else:
            if operable_arr[i]:
                hold_count += 1
                tp_level = entry_price + tp_mult * entry_atr
                sp_level = entry_price - 0.5 * tp_mult * entry_atr
                if close_arr[i] >= tp_level or close_arr[i] <= sp_level or hold_count >= hold_max:
                    exits[i] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    hold_count = 0
            # en barras no operables (hora 00:00) no se evalua ninguna salida:
            # se difiere a la siguiente barra operable.

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits