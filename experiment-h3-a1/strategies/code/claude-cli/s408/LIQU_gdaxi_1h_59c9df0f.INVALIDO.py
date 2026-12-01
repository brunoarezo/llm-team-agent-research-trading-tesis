import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_hueco": (0.3, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "stop_sigma": (0.4, 3.5, "float"),
}


def indicators(df, k_hueco, hold_bars, stop_sigma):
    date_s = pd.Series(df.index.normalize(), index=df.index)

    # Primera barra del día: cambia la fecha respecto a la barra anterior (shift positivo = pasado).
    is_first_bar = date_s.ne(date_s.shift(1))
    is_first_bar.iloc[0] = True

    # Última barra del día: su posición coincide con la posición máxima del grupo-día.
    pos = pd.Series(np.arange(len(df)), index=df.index)
    last_pos_of_day = pos.groupby(date_s).transform("max")
    is_last_bar = pos.eq(last_pos_of_day)

    # Cierre del día hábil anterior (shift positivo entre días: solo pasado).
    daily_close = df["close"].groupby(date_s).last()
    prev_day_close_by_date = daily_close.shift(1)
    prev_day_close = date_s.map(prev_day_close_by_date)

    # Volatilidad rodante de retornos horarios, desplazada 1 para no incluir la barra actual.
    ret = df["close"].pct_change()
    sigma = ret.rolling(120).std().shift(1)

    # Hueco de apertura respecto al cierre del día hábil anterior.
    gap = df["open"] / prev_day_close - 1.0

    # Posición del cierre dentro del rango de la barra (solo tiene sentido en la primera barra).
    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    range_pos = (df["close"] - df["low"]) / rng

    # Low de la primera barra del día, propagado a todo el día (solo usa el propio día, nunca el siguiente).
    first_bar_low = df["low"].where(is_first_bar).groupby(date_s).transform("first")

    cond_a = gap < (-k_hueco * sigma)
    cond_b = range_pos >= 0.5
    signal_day = is_first_bar & cond_a & cond_b

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["sigma"] = sigma
    out["range_pos"] = range_pos
    out["prev_day_close"] = prev_day_close
    out["first_bar_low"] = first_bar_low
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["cond_a"] = cond_a
    out["cond_b"] = cond_b
    out["signal_day"] = signal_day
    return out


def generate_signals(df, k_hueco, hold_bars, stop_sigma):
    ind = indicators(df, k_hueco, hold_bars, stop_sigma)

    n = len(df)
    close = df["close"].to_numpy()
    prev_day_close = ind["prev_day_close"].to_numpy()
    sigma = ind["sigma"].to_numpy()
    first_bar_low = ind["first_bar_low"].to_numpy()
    is_last_bar = ind["is_last_bar"].to_numpy()
    is_first_bar = ind["is_first_bar"].to_numpy()

    # Señal elegible: la barra ANTERIOR (shift positivo = pasado) fue la primera barra válida del día.
    # Eso coloca la entrada exactamente en la segunda barra del día.
    eligible_raw = ind["signal_day"].shift(1).fillna(False).to_numpy()
    eligible = eligible_raw & (~is_first_bar)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0
    target = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_pos:
            bars_held += 1
            exit_now = False
            if np.isfinite(target) and close[i] > target:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True
            elif np.isfinite(stop_level) and close[i] < stop_level:
                exit_now = True
            elif is_last_bar[i]:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_pos = False

        if (not in_pos) and eligible[i] and np.isfinite(prev_day_close[i]) and np.isfinite(sigma[i]) and np.isfinite(first_bar_low[i]):
            entries[i] = True
            in_pos = True
            bars_held = 0
            target = prev_day_close[i]
            stop_level = first_bar_low[i] - stop_sigma * sigma[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits