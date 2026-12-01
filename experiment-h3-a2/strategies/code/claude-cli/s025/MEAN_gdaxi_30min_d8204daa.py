import numpy as np
import pandas as pd
import math

# Horarios institucionales fijos (no son parámetros libres: no se "ajustan",
# describen el mecanismo de mercado que sustenta la tesis).
CLOSE_HOUR, CLOSE_MINUTE = 17, 30   # subasta de cierre del contado alemán (Xetra)
OPEN_HOUR, OPEN_MINUTE = 9, 0       # apertura del contado alemán (Xetra) del día siguiente

PARAM_SPACE = {
    "n_ret": (1, 8, "int"),          # nº de barras de 30min para el retorno acumulado (idea: 2 = última hora)
    "k_thresh": (0.3, 2.5, "float"), # múltiplo de la desv. típica histórica para disparar la entrada
    "vol_lookback": (10, 40, "int"), # nº de ocurrencias (días) para las líneas base de vol/std
    "tp_std": (0.1, 1.5, "float"),   # objetivo de recuperación, en desviaciones, para salida anticipada
    "max_hold_bars": (4, 16, "int"), # stop temporal máximo en barras
}


def _time_of_day_baselines(df, ret_n, vol_lookback):
    """Calcula, para cada barra, estadísticos históricos de su misma franja
    horaria usando solo información pasada (shift(1) antes del rolling)."""
    tmp = pd.DataFrame({"ret_n": ret_n, "volume": df["volume"]}, index=df.index)
    time_key = df.index.time
    grp = tmp.groupby(time_key)

    ret_n_std_hist = grp["ret_n"].transform(
        lambda s: s.shift(1).rolling(vol_lookback, min_periods=5).std()
    )
    vol_baseline = grp["volume"].transform(
        lambda s: s.shift(1).rolling(vol_lookback, min_periods=5).median()
    )
    return ret_n_std_hist, vol_baseline


def indicators(df, n_ret, k_thresh, vol_lookback, tp_std, max_hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = np.log(close / close.shift(1))
    ret_n = ret.rolling(n_ret).sum()

    ret_n_std_hist, vol_baseline = _time_of_day_baselines(df, ret_n, vol_lookback)

    is_close_bar = (df.index.hour == CLOSE_HOUR) & (df.index.minute == CLOSE_MINUTE)
    is_open_bar = (df.index.hour == OPEN_HOUR) & (df.index.minute == OPEN_MINUTE)

    entry_threshold = -k_thresh * ret_n_std_hist
    vol_ratio = volume / vol_baseline

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_n"] = ret_n
    out["ret_n_std_hist"] = ret_n_std_hist
    out["vol_baseline"] = vol_baseline
    out["vol_ratio"] = vol_ratio
    out["entry_threshold"] = entry_threshold
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, n_ret, k_thresh, vol_lookback, tp_std, max_hold_bars):
    ind = indicators(df, n_ret, k_thresh, vol_lookback, tp_std, max_hold_bars)

    close = df["close"]
    volume = df["volume"]

    ret_n = ind["ret_n"]
    ret_n_std_hist = ind["ret_n_std_hist"]
    vol_baseline = ind["vol_baseline"]

    is_close_bar = (df.index.hour == CLOSE_HOUR) & (df.index.minute == CLOSE_MINUTE)
    is_open_bar = (df.index.hour == OPEN_HOUR) & (df.index.minute == OPEN_MINUTE)

    cond_ret = ret_n < (-k_thresh * ret_n_std_hist)
    cond_vol = volume > vol_baseline

    raw_entry = (is_close_bar & cond_ret & cond_vol).fillna(False)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy(copy=True)
    is_open_bar_arr = np.asarray(is_open_bar, dtype=bool)
    raw_entry_arr = np.asarray(raw_entry, dtype=bool)
    std_arr = ret_n_std_hist.to_numpy(copy=True)
    date_arr = df.index.normalize().to_numpy()

    in_position = False
    entry_price = 0.0
    entry_std = 0.0
    entry_date = None
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = False

            if entry_std > 0.0 and close_vals[i] >= entry_price * (1.0 + tp_std * entry_std):
                exit_now = True

            if is_open_bar_arr[i] and entry_date is not None and date_arr[i] > entry_date:
                exit_now = True

            if bars_held >= max_hold_bars:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
        else:
            if raw_entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                s = std_arr[i]
                entry_std = s if (s == s and s > 0.0) else 0.0  # s==s descarta NaN
                entry_date = date_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits