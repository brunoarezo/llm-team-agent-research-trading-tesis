import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_rng": (8, 40, "int"),
    "w_cls": (2, 15, "int"),
    "hold_max": (10, 60, "int"),
    "w_exit": (3, 20, "int"),
}


def indicators(df, w_rng, w_cls, hold_max, w_exit):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Rango verdadero de cada barra (solo usa datos de la barra actual y la anterior)
    tr = pd.concat([high, prev_close], axis=1).max(axis=1) - pd.concat(
        [low, prev_close], axis=1
    ).min(axis=1)

    # Mayor TR de las w_rng barras ANTERIORES (no incluye la barra actual)
    roll_max_tr_prior = tr.shift(1).rolling(window=w_rng, min_periods=w_rng).max()

    # Minimo close de las w_cls barras ANTERIORES (no incluye la barra actual)
    roll_min_close_prior = close.shift(1).rolling(window=w_cls, min_periods=w_cls).min()

    # Maximo close de las w_exit barras ANTERIORES, usado para la condicion de salida
    roll_max_close_prior_exit = close.shift(1).rolling(window=w_exit, min_periods=w_exit).max()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["roll_max_tr_prior"] = roll_max_tr_prior
    out["roll_min_close_prior"] = roll_min_close_prior
    out["roll_max_close_prior_exit"] = roll_max_close_prior_exit
    return out


def generate_signals(df, w_rng, w_cls, hold_max, w_exit):
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    n = len(df)

    ind = indicators(df, w_rng, w_cls, hold_max, w_exit)
    tr = ind["tr"].to_numpy()
    roll_max_tr_prior = ind["roll_max_tr_prior"].to_numpy()
    roll_min_close_prior = ind["roll_min_close_prior"].to_numpy()
    roll_max_close_prior_exit = ind["roll_max_close_prior_exit"].to_numpy()

    # Hora del broker, para excluir la barra de medianoche
    try:
        hours = pd.DatetimeIndex(df.index).hour.to_numpy()
    except Exception:
        hours = np.full(n, -1)

    # Señal cruda de entrada (condiciones 1, 2 y 3), sin considerar posicion abierta
    cond1 = tr > roll_max_tr_prior
    cond2 = close < open_
    cond3 = close < roll_min_close_prior
    valid = (
        ~np.isnan(roll_max_tr_prior)
        & ~np.isnan(roll_min_close_prior)
    )
    not_midnight = hours != 0
    raw_entry = cond1 & cond2 & cond3 & valid & not_midnight

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    pending_exit = False

    for t in range(n):
        if pending_exit:
            # La condicion de salida se cumplio en una barra de medianoche:
            # se ejecuta al cierre de la barra siguiente (04:00)
            exits[t] = True
            in_position = False
            pending_exit = False
            continue

        if in_position:
            bars_held += 1
            cond_a = (
                not np.isnan(roll_max_close_prior_exit[t])
                and close[t] > roll_max_close_prior_exit[t]
            )
            cond_b = bars_held >= hold_max
            if cond_a or cond_b:
                if hours[t] == 0:
                    pending_exit = True
                else:
                    exits[t] = True
                    in_position = False
        else:
            if raw_entry[t]:
                entries[t] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits