import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 6, "int"),
    "k_barras": (4, 12, "int"),
    "umbral_ret": (0.05, 0.60, "float"),
    "hold_bars": (2, 10, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, hora_inicio, k_barras, umbral_ret, hold_bars, stop_atr):
    hora_inicio = int(hora_inicio)
    k_barras = int(k_barras)

    close_shift1 = df["close"].shift(1)
    close_shiftk = df["close"].shift(k_barras)
    sesion_ret = (close_shift1 - close_shiftk) / close_shiftk * 100.0

    atr14 = _atr(df, 14)

    is_hora_inicio = (df.index.hour == hora_inicio).astype(int)

    out = pd.DataFrame(index=df.index)
    out["sesion_ret_pct"] = sesion_ret
    out["atr14"] = atr14
    out["is_hora_inicio"] = is_hora_inicio
    return out


def generate_signals(df, hora_inicio, k_barras, umbral_ret, hold_bars, stop_atr):
    hora_inicio = int(hora_inicio)
    k_barras = int(k_barras)
    hold_bars = int(hold_bars)

    ind = indicators(df, hora_inicio, k_barras, umbral_ret, hold_bars, stop_atr)

    is_hora_inicio = ind["is_hora_inicio"].astype(bool)
    sesion_ret = ind["sesion_ret_pct"]
    atr_prev = ind["atr14"].shift(1)

    entries = is_hora_inicio & (sesion_ret > umbral_ret) & sesion_ret.notna()

    n = len(df)
    entries_arr = entries.to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = atr_prev.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = np.flatnonzero(entries_arr)
    for i in entry_idx:
        entry_low = low_arr[i]
        atr_val = atr_arr[i]
        if np.isnan(atr_val):
            stop_level = -np.inf
        else:
            stop_level = entry_low - stop_atr * atr_val

        time_exit = min(i + hold_bars, n - 1)
        exit_i = time_exit
        for j in range(i + 1, time_exit + 1):
            if low_arr[j] < stop_level:
                exit_i = j
                break
        exits_arr[exit_i] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits