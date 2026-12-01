import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d_semana": (0, 4, "int"),        # 0=lunes ... 4=viernes
    "n_prev": (5, 30, "int"),         # ventana para momentum previo y ATR
    "umbral_prev": (0.005, 0.06, "float"),  # umbral de retorno log previo
    "hold_bars": (2, 20, "int"),      # barras en posición
    "stop_atr": (0.5, 4.0, "float"),  # multiplo de ATR relativo para el stop
}


def indicators(df, d_semana, n_prev, umbral_prev, hold_bars, stop_atr):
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
    atr_prev = tr.rolling(window=n_prev, min_periods=n_prev).mean()

    ret_prev = np.log(close / close.shift(n_prev))

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    # El día de la barra ANTERIOR se compara con el de la barra actual:
    # esto solo usa información ya cerrada (shift hacia atrás), nunca futura.
    prev_dow = dow.shift(1)
    is_boundary = ((prev_dow == float(d_semana)) & (dow != float(d_semana))).astype(float)

    out = pd.DataFrame(
        {
            "ret_prev": ret_prev,
            "atr_prev": atr_prev,
            "dow": dow,
            "is_boundary": is_boundary,
        },
        index=df.index,
    )
    return out


def generate_signals(df, d_semana, n_prev, umbral_prev, hold_bars, stop_atr):
    ind = indicators(df, d_semana, n_prev, umbral_prev, hold_bars, stop_atr)

    close = df["close"].values
    is_boundary = ind["is_boundary"].fillna(0.0).values.astype(bool)
    ret_prev = ind["ret_prev"].values
    atr_prev = ind["atr_prev"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_price = np.nan
    entry_atr_rel = np.nan

    for i in range(n):
        if not in_position:
            # is_boundary[i] se calcula solo con dow de la barra actual y de la
            # barra anterior (ambas ya cerradas al llegar a i): sin datos futuros.
            if is_boundary[i] and not np.isnan(ret_prev[i]) and ret_prev[i] > -umbral_prev:
                entries[i] = True
                in_position = True
                entry_bar = i
                entry_price = close[i]
                atr_i = atr_prev[i]
                entry_atr_rel = (atr_i / entry_price) if (entry_price > 0 and not np.isnan(atr_i)) else np.nan
        else:
            bars_held = i - entry_bar
            cum_ret = np.log(close[i] / entry_price) if entry_price > 0 else 0.0

            hit_hold = bars_held >= hold_bars
            if not np.isnan(entry_atr_rel):
                stop_level = -stop_atr * entry_atr_rel
                hit_stop = cum_ret < stop_level
            else:
                hit_stop = False

            if hit_hold or hit_stop:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_price = np.nan
                entry_atr_rel = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s