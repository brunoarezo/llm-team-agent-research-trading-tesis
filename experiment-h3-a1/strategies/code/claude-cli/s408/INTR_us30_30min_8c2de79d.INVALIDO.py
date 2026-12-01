import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_prim": (3, 10, "int"),
    "umbral_caida": (0.0005, 0.02, "float"),
    "umbral_recup": (0.1, 0.7, "float"),
    "hold_bars": (1, 10, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _day_key(df):
    # Clave de día usando solo la fecha del índice (estructura de calendario,
    # no información de precios futura).
    return df.index.floor("D")


def indicators(df, n_prim, umbral_caida, umbral_recup, hold_bars, stop_atr):
    day_key = _day_key(df)
    grp = df.groupby(day_key)

    bar_num = grp.cumcount() + 1
    day_open = grp["open"].transform("first")
    day_max_bar = grp["open"].transform("size")
    cum_min_low = grp["low"].cummin()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()
    atr_prev = atr.shift(1)

    drawdown_frac = (day_open - df["low"]) / day_open

    rng = df["high"] - df["low"]
    recup_frac = pd.Series(
        np.where(rng.values > 0, (df["close"].values - df["low"].values) / rng.values, 0.0),
        index=df.index,
    )

    # Marca cuando la barra actual establece un nuevo mínimo (o empata) del
    # día hasta el momento, y pertenece a la primera mitad (bar_num <= n_prim-1,
    # para que la barra siguiente j+1 todavia caiga dentro de las n_prim barras).
    is_running_min = (df["low"] == cum_min_low) & (bar_num <= (n_prim - 1))

    stop_distance = stop_atr * atr_prev

    out = pd.DataFrame(
        {
            "bar_num": bar_num.astype(float),
            "day_max_bar": day_max_bar.astype(float),
            "day_open": day_open,
            "cum_min_low": cum_min_low,
            "drawdown_frac": drawdown_frac,
            "recup_frac": recup_frac,
            "atr": atr,
            "atr_prev": atr_prev,
            "is_running_min": is_running_min.astype(float),
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_prim, umbral_caida, umbral_recup, hold_bars, stop_atr):
    ind = indicators(df, n_prim, umbral_caida, umbral_recup, hold_bars, stop_atr)

    cond_caida = ind["drawdown_frac"] >= umbral_caida
    cond_recup = ind["recup_frac"] >= umbral_recup
    signal_bar = (ind["is_running_min"] > 0.5) & cond_caida & cond_recup

    # La entrada se dispara en la barra INMEDIATAMENTE SIGUIENTE a la que
    # marcó el mínimo (uso de shift(1), hacia atrás: nunca información futura).
    entries_raw = signal_bar.shift(1).fillna(False).astype(bool)

    # Verifica que la barra actual sea realmente consecutiva (mismo día,
    # bar_num = bar_num_anterior + 1), para evitar arrastrar la señal a
    # través de un salto de día.
    bar_num = ind["bar_num"]
    prev_bar_num = bar_num.shift(1)
    consecutive = (bar_num == (prev_bar_num + 1)).fillna(False)

    entries_raw = entries_raw & consecutive & ind["atr_prev"].notna()

    n = len(df)
    low = df["low"].to_numpy()
    open_ = df["open"].to_numpy()
    atr_prev_vals = ind["atr_prev"].to_numpy()
    bar_num_vals = ind["bar_num"].to_numpy()
    day_max_bar_vals = ind["day_max_bar"].to_numpy()
    entries_raw_vals = entries_raw.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    stop_level = 0.0
    bars_held = 0

    for i in range(n):
        if not in_pos:
            if entries_raw_vals[i]:
                entries_arr[i] = True
                in_pos = True
                entry_price = open_[i]
                stop_level = entry_price - stop_atr * atr_prev_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            hit_stop = low[i] <= stop_level
            time_exit = bars_held >= hold_bars
            day_end = bar_num_vals[i] >= day_max_bar_vals[i]
            if hit_stop or time_exit or day_end:
                exits_arr[i] = True
                in_pos = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits