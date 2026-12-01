import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "n_barras_debilidad": (2, 12, "int"),
    "hold_bars": (2, 18, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_period": (7, 28, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, dia_semana, n_barras_debilidad, hold_bars, tp_atr, atr_period):
    weekday = df.index.dayofweek
    ret_reciente = df["close"].pct_change(n_barras_debilidad)
    atr = _atr(df, atr_period)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["ret_reciente"] = ret_reciente
    out["atr"] = atr
    out["is_target_day"] = (weekday == dia_semana).astype(int)
    out["is_weak"] = (ret_reciente <= 0).astype(int)
    return out


def generate_signals(df, dia_semana, n_barras_debilidad, hold_bars, tp_atr, atr_period):
    ind = indicators(df, dia_semana, n_barras_debilidad, hold_bars, tp_atr, atr_period)

    weekday = ind["weekday"]
    ret_reciente = ind["ret_reciente"]
    atr = ind["atr"]

    valid = ret_reciente.notna() & atr.notna()
    entries = (weekday == dia_semana) & (ret_reciente <= 0) & valid
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].values
    atr_vals = atr.values
    entries_arr = entries.values

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            cum_ret = close[i] - entry_price
            tp_level = tp_atr * entry_atr if not np.isnan(entry_atr) else np.inf

            if bars_held >= hold_bars or cum_ret >= tp_level:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_price = close[i]
            entry_atr = atr_vals[i]

    entries_out = pd.Series(entries_arr, index=df.index)
    exits_out = pd.Series(exits, index=df.index)

    return entries_out, exits_out