import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (7, 14, "int"),
    "n_manana": (2, 8, "int"),
    "n_atr": (5, 30, "int"),
    "k": (0.3, 2.5, "float"),
    "hold_bars": (2, 10, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_entrada, n_manana, n_atr, k, hold_bars):
    close = df["close"]
    hora = df.index.hour

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # retorno acumulado del bloque de mañana europea: suma de retornos de las
    # n_manana barras cerradas anteriores a la barra actual (sin incluirla)
    ret1 = close.pct_change()
    morning_ret = ret1.rolling(window=n_manana, min_periods=n_manana).sum().shift(1)

    # minimo del bloque de mañana europea (n_manana barras cerradas previas)
    morning_low = df["low"].rolling(window=n_manana, min_periods=n_manana).min().shift(1)

    atr_prev = atr.shift(1)

    is_entry_hour = (hora == hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["morning_ret"] = morning_ret
    out["morning_low"] = morning_low
    out["atr_prev"] = atr_prev
    out["is_entry_hour"] = is_entry_hour.astype(int)
    out["threshold"] = k * atr_prev

    return out


def generate_signals(df, hora_entrada, n_manana, n_atr, k, hold_bars):
    ind = indicators(df, hora_entrada, n_manana, n_atr, k, hold_bars)
    close = df["close"]
    n = len(df)

    is_entry_hour = ind["is_entry_hour"].astype(bool)
    morning_ret = ind["morning_ret"]
    morning_low = ind["morning_low"]
    atr_prev = ind["atr_prev"]

    valid = morning_ret.notna() & morning_low.notna() & atr_prev.notna()

    # condicion de direccion: retorno positivo de la manana y magnitud
    # supera k veces el ATR medio previo (normalizado como retorno)
    atr_ret_prev = atr_prev / close.shift(1)
    strong_move = morning_ret > (k * atr_ret_prev)

    raw_entry = is_entry_hour & valid & (morning_ret > 0) & strong_move

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    low_stop_vals = morning_low.values
    raw_entry_vals = raw_entry.values

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                stop_level = low_stop_vals[i]
        else:
            bars_since_entry = i - entry_idx
            hit_time_exit = bars_since_entry >= hold_bars
            hit_stop_exit = close_vals[i] < stop_level if not np.isnan(stop_level) else False

            if hit_time_exit or hit_stop_exit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits