import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (6, 30, "int"),
    "comp_max": (1.0, 4.0, "float"),
    "hold_bars": (4, 25, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def _atr(df, length=50):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(length, min_periods=length).mean()
    return atr


def indicators(df, n_rango, comp_max, hold_bars, take_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr_l = _atr(df, 50)

    # Rango de n_rango barras terminadas en t-2 (excluye t y t-1)
    hh_prev = high.shift(2).rolling(n_rango, min_periods=n_rango).max()
    ll_prev = low.shift(2).rolling(n_rango, min_periods=n_rango).min()

    rango_amplitud = hh_prev - ll_prev
    compresion = rango_amplitud / atr_l

    close_prev1 = close.shift(1)

    breakout_bar1 = close_prev1 > hh_prev
    breakout_bar2 = close > hh_prev
    extiende = close > close_prev1

    out = pd.DataFrame(index=df.index)
    out["atr_l"] = atr_l
    out["hh_prev"] = hh_prev
    out["ll_prev"] = ll_prev
    out["compresion"] = compresion
    out["breakout_bar1"] = breakout_bar1.astype(float)
    out["breakout_bar2"] = breakout_bar2.astype(float)
    out["extiende"] = extiende.astype(float)
    out["comp_max"] = comp_max
    out["hold_bars"] = hold_bars
    out["take_atr"] = take_atr
    return out


def generate_signals(df, n_rango, comp_max, hold_bars, take_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr_l = _atr(df, 50)

    hh_prev = high.shift(2).rolling(n_rango, min_periods=n_rango).max()
    ll_prev = low.shift(2).rolling(n_rango, min_periods=n_rango).min()

    rango_amplitud = hh_prev - ll_prev
    compresion = rango_amplitud / atr_l

    close_prev1 = close.shift(1)

    cond_compresion = compresion <= comp_max
    cond_breakout1 = close_prev1 > hh_prev
    cond_breakout2 = close > hh_prev
    cond_extiende = close > close_prev1

    entry_signal = (
        cond_compresion & cond_breakout1 & cond_breakout2 & cond_extiende
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entry_signal.values)[0]

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    ll_prev_entry = np.nan
    atr_at_entry = np.nan
    take_price = np.nan

    entry_price_arr = close.values
    high_arr = high.values
    low_arr = low.values
    close_arr = close.values
    ll_prev_arr = ll_prev.values
    atr_arr = atr_l.values

    entry_set = set(entry_idx.tolist())

    i = 0
    while i < n:
        if not in_position:
            if i in entry_set and i + 1 < n:
                # entrada en apertura de t+1
                entries.iloc[i + 1] = True
                in_position = True
                bars_in_trade = 0
                entry_price = df["open"].values[i + 1]
                ll_prev_entry = ll_prev_arr[i]
                atr_at_entry = atr_arr[i]
                take_price = entry_price + take_atr * atr_at_entry if not np.isnan(atr_at_entry) else np.nan
                i += 1
                continue
        else:
            bars_in_trade += 1
            cur_close = close_arr[i]

            cond_time = bars_in_trade >= hold_bars
            cond_tail_cut = (not np.isnan(ll_prev_entry)) and (cur_close < ll_prev_entry)
            cond_take = (not np.isnan(take_price)) and (cur_close >= take_price)

            if cond_time or cond_tail_cut or cond_take:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                ll_prev_entry = np.nan
                atr_at_entry = np.nan
                take_price = np.nan
        i += 1

    if in_position:
        exits.iloc[-1] = True

    return entries, exits