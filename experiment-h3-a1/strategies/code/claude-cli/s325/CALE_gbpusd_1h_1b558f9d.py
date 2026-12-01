import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "hold_bars": (4, 40, "int"),
    "tp": (0.5, 4.0, "float"),
    "n_atr": (5, 30, "int"),
}


def indicators(df, dia_entrada, hold_bars, tp, n_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # retorno diario del día hábil anterior ya cerrado: se calcula sobre
    # el primer close de cada día, comparado contra el primer close del día
    # anterior, ambos ya conocidos al inicio del día actual.
    day = df.index.normalize()
    day_series = pd.Series(day, index=df.index)
    first_close_of_day = close.groupby(day_series).transform("first")
    # retorno del "día anterior" visto desde cualquier barra del día actual:
    # comparamos el primer close del día actual (apertura del día) contra el
    # primer close del día anterior -> pero eso no está disponible hasta que
    # el día anterior cerró. Usamos el último close conocido de la barra
    # anterior al cambio de día (close de la última barra del día previo)
    # frente al close de la última barra dos días atrás.
    is_first_bar_of_day = day_series != day_series.shift(1)
    last_close_prev_day = close.shift(1).where(is_first_bar_of_day).ffill()
    last_close_prev_prev_day = last_close_prev_day.where(
        is_first_bar_of_day
    ).shift(1).ffill()
    prev_day_return = (last_close_prev_day - last_close_prev_prev_day) / last_close_prev_prev_day

    weekday = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_day_return"] = prev_day_return
    out["weekday"] = weekday
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(int)
    return out


def generate_signals(df, dia_entrada, hold_bars, tp, n_atr):
    ind = indicators(df, dia_entrada, hold_bars, tp, n_atr)
    close = df["close"]

    is_target_day = ind["weekday"] == dia_entrada
    is_first_bar = ind["is_first_bar_of_day"].astype(bool)
    weak_prev_day = ind["prev_day_return"] < 0

    entries = is_target_day & is_first_bar & weak_prev_day
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = ind["atr"].values
    entry_idx = np.where(entries.values)[0]

    for idx in entry_idx:
        entry_price = close_vals[idx]
        atr_at_entry = atr_vals[idx]
        exit_i = min(idx + hold_bars, n - 1)

        if np.isnan(atr_at_entry):
            exits.iloc[exit_i] = True
            continue

        target_hit_i = None
        upper = idx + hold_bars
        upper = min(upper, n - 1)
        for j in range(idx + 1, upper + 1):
            cum_ret = (close_vals[j] - entry_price) / entry_price
            if cum_ret >= tp * (atr_at_entry / entry_price):
                target_hit_i = j
                break

        final_i = target_hit_i if target_hit_i is not None else exit_i
        exits.iloc[final_i] = True

    return entries, exits