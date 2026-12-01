import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (18, 25, "int"),       # hora de inicio de la ventana fina (mod 24); cubre 21,22,23,0(=24),1(=25)
    "ventana_horas": (2, 8, "int"),    # duracion de la ventana de libro fino
    "k_atr": (0.5, 2.5, "float"),      # multiplicador de ATR relativo para calificar el desplazamiento
    "atr_len": (24, 120, "int"),       # barras para ATR y mediana de volumen
    "hold": (1, 8, "int"),             # barras maximas en posicion
}


def _window_hours(hora_ini, ventana_horas):
    start = hora_ini % 24
    return [(start + k) % 24 for k in range(ventana_horas)]


def indicators(df, hora_ini, ventana_horas, k_atr, atr_len, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()
    atr_pct = atr / close

    vol_median = volume.rolling(window=atr_len, min_periods=atr_len).median()

    ret = close.pct_change()

    hours = pd.Series(df.index.hour, index=df.index)
    win_hours = _window_hours(hora_ini, ventana_horas)
    in_window = hours.isin(win_hours).astype(float)

    # umbral causal: usa ATR% y mediana de volumen de la barra previa (evita auto-referencia)
    threshold = k_atr * atr_pct.shift(1)

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr": atr,
            "atr_pct": atr_pct,
            "vol_median": vol_median,
            "threshold": threshold,
            "in_window": in_window,
            "hold_param": pd.Series(hold, index=df.index, dtype=float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ini, ventana_horas, k_atr, atr_len, hold):
    ind = indicators(df, hora_ini, ventana_horas, k_atr, atr_len, hold)

    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ret = ind["ret"]
    threshold = ind["threshold"]
    in_window = ind["in_window"] > 0.5

    vol_median_prev = ind["vol_median"].shift(1)

    cond_move = (ret < 0) & ((-ret) > threshold)
    cond_vol = volume < vol_median_prev
    cond_vol = cond_vol.fillna(False)
    cond_move = cond_move.fillna(False)

    entries_bool = (cond_move & cond_vol & in_window).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close_arr = close.to_numpy()
    open_arr = open_.to_numpy()
    entries_idx = np.where(entries_bool.to_numpy())[0]

    for i in entries_idx:
        entry_open = open_arr[i]
        last_bar = min(i + hold, n - 1)
        exit_i = last_bar
        for j in range(i + 1, last_bar + 1):
            if close_arr[j] >= entry_open:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    entries = entries_bool
    exits = exits.fillna(False)

    return entries, exits