import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "barra_del_dia": (0, 5, "int"),
    "lookback_bars": (3, 24, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_mult": (0.5, 4.0, "float"),
}


def indicators(df, dia_entrada, barra_del_dia, lookback_bars, hold_bars, tp_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_lookback = close.pct_change(lookback_bars)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr30 = tr.rolling(30).mean()

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    bar_of_day = pd.Series(
        df.groupby(df.index.date).cumcount(), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["ret_lookback"] = ret_lookback
    out["atr30"] = atr30
    out["weekday"] = weekday
    out["bar_of_day"] = bar_of_day
    return out


def generate_signals(df, dia_entrada, barra_del_dia, lookback_bars, hold_bars, tp_mult):
    ind = indicators(df, dia_entrada, barra_del_dia, lookback_bars, hold_bars, tp_mult)
    close = df["close"]
    n = len(df)

    weekday = ind["weekday"]
    bar_of_day = ind["bar_of_day"]
    ret_lookback = ind["ret_lookback"]
    atr30 = ind["atr30"]

    is_target_bar = (weekday == dia_entrada) & (bar_of_day == barra_del_dia)
    weakness_filter = ret_lookback < 0

    entries_cond = is_target_bar & weakness_filter & ret_lookback.notna() & atr30.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_list = np.where(entries_cond.values)[0]

    for i in entry_idx_list:
        entries.iloc[i] = True
        entry_price = close.iloc[i]
        atr_at_entry = atr30.iloc[i]
        if pd.isna(atr_at_entry):
            continue
        tp_level = entry_price + tp_mult * atr_at_entry

        exit_i = min(i + hold_bars, n - 1)

        tp_hit_i = None
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            if close.iloc[j] >= tp_level:
                tp_hit_i = j
                break

        final_exit_i = tp_hit_i if tp_hit_i is not None else exit_i
        if final_exit_i < n:
            exits.iloc[final_exit_i] = True

    return entries, exits