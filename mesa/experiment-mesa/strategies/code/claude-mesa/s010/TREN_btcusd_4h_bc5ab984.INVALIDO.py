import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "q": (2, 4, "int"),
    "W": (300, 900, "int"),
    "vr_min": (1.05, 1.45, "float"),
    "hold_max": (10, 30, "int"),
}

_ROOF_WINDOW = 30  # 30 barras = 5 dias en 4h, fija por diseño, no es parametro


def indicators(df, q, W, vr_min, hold_max):
    close = df["close"].astype(float)

    log_ret = np.log(close) - np.log(close.shift(1))
    rq = np.log(close) - np.log(close.shift(q))

    var1 = log_ret.rolling(window=W, min_periods=W).var(ddof=1)
    varq = rq.rolling(window=W, min_periods=W).var(ddof=1)
    vr = (varq / q) / var1

    # Techo/soporte de los 30 cierres PREVIOS (excluye la barra actual: shift(1)
    # antes del rolling, para no comparar el cierre contra un maximo que lo
    # incluye a el mismo).
    roof_prev = close.shift(1).rolling(window=_ROOF_WINDOW, min_periods=_ROOF_WINDOW).max()
    roof_prev_lag1 = roof_prev.shift(1)
    median_prev = close.shift(1).rolling(window=_ROOF_WINDOW, min_periods=_ROOF_WINDOW).median()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rq"] = rq
    out["var1"] = var1
    out["varq"] = varq
    out["vr"] = vr
    out["roof_prev"] = roof_prev
    out["roof_prev_lag1"] = roof_prev_lag1
    out["median_prev"] = median_prev
    return out


def generate_signals(df, q, W, vr_min, hold_max):
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)
    n = len(df)
    idx = df.index

    ind = indicators(df, q, W, vr_min, hold_max)
    vr = ind["vr"]
    roof_prev = ind["roof_prev"]
    roof_prev_lag1 = ind["roof_prev_lag1"]
    median_prev = ind["median_prev"]

    habilitador = vr >= vr_min
    breakout_now = close > roof_prev
    breakout_prev_not = close.shift(1) <= roof_prev_lag1

    event = (habilitador & breakout_now & breakout_prev_not).fillna(False).to_numpy()

    close_v = close.to_numpy()
    open_v = open_.to_numpy()
    median_prev_v = median_prev.to_numpy()

    def is_tradable(i):
        if i < 0 or i >= n:
            return False
        try:
            return idx[i].hour != 0
        except AttributeError:
            return True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_bar_idx = -1
    pending_entry_exec = None
    pending_exit_exec = None

    for i in range(n):
        # Ejecutar entrada pendiente programada para esta barra
        if pending_entry_exec == i:
            entries[i] = True
            in_position = True
            entry_price = open_v[i]
            entry_bar_idx = i
            pending_entry_exec = None

        # Ejecutar salida pendiente programada para esta barra
        if pending_exit_exec == i:
            exits[i] = True
            in_position = False
            entry_price = np.nan
            entry_bar_idx = -1
            pending_exit_exec = None

        if in_position and pending_exit_exec is None:
            bars_since_entry = i - entry_bar_idx
            med = median_prev_v[i]
            cond_support = (not np.isnan(med)) and (close_v[i] < med)
            cond_hold = bars_since_entry >= hold_max
            cond_stop = close_v[i] < 0.92 * entry_price

            if cond_support or cond_hold or cond_stop:
                exec_bar = i + 1
                while exec_bar < n and not is_tradable(exec_bar):
                    exec_bar += 1
                if exec_bar < n:
                    pending_exit_exec = exec_bar

        elif (not in_position) and pending_entry_exec is None:
            if event[i]:
                exec_bar = i + 1
                while exec_bar < n and not is_tradable(exec_bar):
                    exec_bar += 1
                if exec_bar < n:
                    pending_entry_exec = exec_bar

    entradas = pd.Series(entries, index=df.index)
    salidas = pd.Series(exits, index=df.index)
    return entradas, salidas