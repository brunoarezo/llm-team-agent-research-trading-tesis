import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "calm_mult": (0.8, 2.0, "float"),
    "trend_len": (10, 60, "int"),
    "hold_bars": (3, 20, "int"),
    "stop_k": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_len, calm_mult, trend_len, hold_bars, stop_k):
    tr = _true_range(df)
    atr = tr.rolling(atr_len).mean()
    sma = df["close"].rolling(trend_len).mean()

    weekday = df.index.weekday
    weekday_series = pd.Series(weekday, index=df.index)
    new_week = weekday_series < weekday_series.shift(1)
    new_week = new_week.fillna(False)

    # Valores de la barra previa (última barra de la semana previa)
    prev_tr_over_atr = (tr / atr).shift(1)
    prev_close_vs_sma = (df["close"] - sma).shift(1)
    prev_close = df["close"].shift(1)
    prev_sma = sma.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma"] = sma
    out["new_week"] = new_week
    out["prev_tr_over_atr"] = prev_tr_over_atr
    out["prev_close_vs_sma"] = prev_close_vs_sma
    out["prev_close"] = prev_close
    out["prev_sma"] = prev_sma
    out["calm_mult_ref"] = calm_mult
    out["hold_bars_ref"] = hold_bars
    out["stop_k_ref"] = stop_k
    return out


def generate_signals(df, atr_len, calm_mult, trend_len, hold_bars, stop_k):
    ind = indicators(df, atr_len, calm_mult, trend_len, hold_bars, stop_k)

    calm = ind["prev_tr_over_atr"] < calm_mult
    above_trend = ind["prev_close"] > ind["prev_sma"]

    valid = ind["prev_tr_over_atr"].notna() & ind["prev_sma"].notna()

    entry_signal = ind["new_week"] & calm & above_trend & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    entry_idx_list = np.where(entry_signal.values)[0]

    in_position = False
    pos_entry_idx = -1
    pos_entry_price = np.nan
    pos_stop_level = np.nan

    entry_set = set(entry_idx_list.tolist())

    for i in range(n):
        if in_position:
            bars_held = i - pos_entry_idx
            stop_hit = close[i] < pos_stop_level
            time_exit = bars_held >= hold_bars
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
        if not in_position and i in entry_set:
            entries.iloc[i] = True
            in_position = True
            pos_entry_idx = i
            pos_entry_price = close[i]
            atr_at_entry = atr_vals[i]
            if np.isnan(atr_at_entry):
                atr_at_entry = 0.0
            pos_stop_level = pos_entry_price - stop_k * atr_at_entry

    return entries, exits