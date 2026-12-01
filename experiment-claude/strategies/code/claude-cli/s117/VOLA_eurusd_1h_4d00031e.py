import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "contr_vol": (0.3, 1.0, "float"),
    "atr_n": (5, 30, "int"),
    "mov_atr": (0.1, 2.0, "float"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, vol_n, contr_vol, atr_n, mov_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    rng = high - low

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # media de volumen de las vol_n barras ANTERIORES a t (sin incluir t)
    vol_ma_prev = volume.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)

    # desplazamiento acumulado de la secuencia bajista: close[t-2] - close[t]
    disp = close.shift(2) - close

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["atr"] = atr
    out["vol_ma_prev"] = vol_ma_prev
    out["disp"] = disp
    out["vol_threshold"] = contr_vol * vol_ma_prev
    out["disp_threshold"] = mov_atr * atr
    return out


def generate_signals(df, vol_n, contr_vol, atr_n, mov_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, vol_n, contr_vol, atr_n, mov_atr, hold_max)
    rng = ind["range"]
    atr = ind["atr"]
    vol_ma_prev = ind["vol_ma_prev"]
    disp = ind["disp"]

    close_t1 = close.shift(1)
    close_t2 = close.shift(2)
    rng_t1 = rng.shift(1)
    rng_t2 = rng.shift(2)

    cond_close_seq = (close < close_t1) & (close_t1 < close_t2)
    cond_range_seq = (rng < rng_t1) & (rng_t1 < rng_t2)
    cond_vol_agotado = volume < (contr_vol * vol_ma_prev)
    cond_desplazamiento = disp > (mov_atr * atr)

    raw_entries = (
        cond_close_seq & cond_range_seq & cond_vol_agotado & cond_desplazamiento
    ).fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    close_t2_arr = close_t2.to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_close_t2 = np.nan
    entry_low_t = np.nan
    hold_count = 0

    for i in range(n):
        if in_position:
            hold_count += 1
            c = close_arr[i]
            invalidado = c < entry_low_t
            recuperado = c > entry_close_t2
            agotado_tiempo = hold_count >= hold_max
            if invalidado or recuperado or agotado_tiempo:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and raw_entries_arr[i] and not np.isnan(close_t2_arr[i]):
            entries_arr[i] = True
            in_position = True
            entry_close_t2 = close_t2_arr[i]
            entry_low_t = low_arr[i]
            hold_count = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits