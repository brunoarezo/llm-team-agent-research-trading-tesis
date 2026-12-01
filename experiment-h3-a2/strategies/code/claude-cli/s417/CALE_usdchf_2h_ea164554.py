import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (6, 24, "int"),
    "thr_atr": (0.5, 2.0, "float"),
    "hold_bars": (3, 16, "int"),
    "tp_atr": (1.0, 2.5, "float"),
}


def _atr(df, lookback):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(lookback, min_periods=lookback).mean()


def indicators(df, lookback, thr_atr, hold_bars, tp_atr):
    close = df["close"]

    # Retorno acumulado de las `lookback` barras cerradas anteriores,
    # usando solo información disponible al cierre de la barra previa.
    ret_cum = (close.shift(1) / close.shift(1 + lookback) - 1.0)

    atr = _atr(df, lookback).shift(1)

    dow = df.index.to_series(index=df.index).dt.dayofweek

    out = pd.DataFrame(index=df.index)
    out["ret_cum"] = ret_cum
    out["atr"] = atr
    out["atr_frac"] = atr / close.shift(1)
    out["thr_level"] = thr_atr * out["atr_frac"]
    out["dow"] = dow
    out["is_mid_week"] = dow.isin([2, 3])
    out["cover_unwind_signal"] = out["is_mid_week"] & (ret_cum < 0) & (ret_cum.abs() > out["thr_level"])
    out["tp_level"] = tp_atr * out["atr_frac"]

    return out


def generate_signals(df, lookback, thr_atr, hold_bars, tp_atr):
    ind = indicators(df, lookback, thr_atr, hold_bars, tp_atr)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal = ind["cover_unwind_signal"].fillna(False).to_numpy()
    tp_level = ind["tp_level"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_tp = np.nan

    for i in range(n):
        if not in_position:
            if signal[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_tp = tp_level[i]
        else:
            bars_held = i - entry_idx
            cum_ret = (close_vals[i] / entry_price) - 1.0
            tp_hit = (not np.isnan(entry_tp)) and (cum_ret >= entry_tp)
            time_hit = bars_held >= hold_bars
            if tp_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_tp = np.nan

    return entries, exits