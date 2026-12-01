import pandas as pd
import numpy as np

# Ventana fija (no libre) para el ATR de filtro de liquidez.
_ATR_WIN = 14

PARAM_SPACE = {
    "zwin": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "range_cap": (1.0, 4.0, "float"),
    "max_hold": (10, 100, "int"),
}


def indicators(df_a, df_b, zwin, entry_z, exit_z, range_cap, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(zwin, min_periods=zwin).mean()
    std_a = log_a.rolling(zwin, min_periods=zwin).std()
    mean_b = log_b.rolling(zwin, min_periods=zwin).mean()
    std_b = log_b.rolling(zwin, min_periods=zwin).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    spread = z_a - z_b
    spread_diff = spread.diff()
    spread_diff_prev = spread_diff.shift(1)
    # Agotamiento del empuje: la última variación es menor en valor absoluto
    # que la anterior -> el flujo del fixing ya está perdiendo fuerza.
    exhaustion = spread_diff.abs() < spread_diff_prev.abs()

    prev_close_a = close_a.shift(1)
    prev_close_b = close_b.shift(1)

    tr_a = pd.concat(
        [
            df_a["high"] - df_a["low"],
            (df_a["high"] - prev_close_a).abs(),
            (df_a["low"] - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_b = pd.concat(
        [
            df_b["high"] - df_b["low"],
            (df_b["high"] - prev_close_b).abs(),
            (df_b["low"] - prev_close_b).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_a = tr_a.rolling(_ATR_WIN, min_periods=_ATR_WIN).mean()
    atr_b = tr_b.rolling(_ATR_WIN, min_periods=_ATR_WIN).mean()

    range_a = df_a["high"] - df_a["low"]
    range_b = df_b["high"] - df_b["low"]

    liquidity_ok = (range_a <= range_cap * atr_a) & (range_b <= range_cap * atr_b)

    # Ventanas de fixing en UTC (basadas únicamente en el timestamp de la
    # propia barra, sin mirar barras futuras).
    minutes_of_day = idx.hour * 60 + idx.minute
    tokyo_window = (minutes_of_day >= 30) & (minutes_of_day <= 90)      # 00:30-01:30 UTC
    london_window = (minutes_of_day >= 900) & (minutes_of_day <= 990)  # 15:00-16:30 UTC
    in_fixing_window = pd.Series(tokyo_window | london_window, index=idx)

    # Proxy causal de "última barra del viernes": viernes y hora tardía UTC.
    friday_close = pd.Series((idx.dayofweek == 4) & (idx.hour >= 21), index=idx)

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "z_a": z_a,
            "z_b": z_b,
            "spread": spread,
            "spread_diff": spread_diff,
            "spread_diff_prev": spread_diff_prev,
            "exhaustion": exhaustion,
            "atr_a": atr_a,
            "atr_b": atr_b,
            "range_a": range_a,
            "range_b": range_b,
            "liquidity_ok": liquidity_ok,
            "in_fixing_window": in_fixing_window,
            "friday_close": friday_close,
        },
        index=idx,
    )

    return out


def generate_signals(df_a, df_b, zwin, entry_z, exit_z, range_cap, max_hold):
    ind = indicators(df_a, df_b, zwin, entry_z, exit_z, range_cap, max_hold)
    idx = ind.index
    n = len(idx)

    spread = ind["spread"]
    raw_long = (
        (spread < -entry_z)
        & ind["exhaustion"]
        & ind["liquidity_ok"]
        & ind["in_fixing_window"]
    )
    raw_short = (
        (spread > entry_z)
        & ind["exhaustion"]
        & ind["liquidity_ok"]
        & ind["in_fixing_window"]
    )
    exit_cond = spread.abs() < exit_z

    # Se copian explícitamente a arrays numpy nuevos (writeable) para evitar
    # mutar buffers de solo lectura provenientes de pandas.
    raw_long_v = raw_long.fillna(False).to_numpy(copy=True)
    raw_short_v = raw_short.fillna(False).to_numpy(copy=True)
    exit_cond_v = exit_cond.fillna(False).to_numpy(copy=True)
    in_window_v = ind["in_fixing_window"].to_numpy(copy=True)
    friday_close_v = ind["friday_close"].to_numpy(copy=True)

    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        exited_this_bar = False

        if position != 0:
            bars_held += 1
            natural_exit = bool(exit_cond_v[i])
            forced_hold = bars_held >= max_hold
            forced_friday = bool(friday_close_v[i])
            # Cierre forzoso al entrar en una nueva ventana de fixing, para
            # no encadenar el efecto de dos fixings distintos en una misma posición.
            new_window_started = (
                bool(in_window_v[i]) and i > 0 and not bool(in_window_v[i - 1])
            )

            if natural_exit or forced_hold or forced_friday or new_window_started:
                if position == 1:
                    long_exit[i] = True
                else:
                    short_exit[i] = True
                position = 0
                bars_held = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            if raw_long_v[i]:
                long_entry[i] = True
                position = 1
                bars_held = 0
            elif raw_short_v[i]:
                short_entry[i] = True
                position = -1
                bars_held = 0

    entries_long = pd.Series(long_entry, index=idx)
    exits_long = pd.Series(long_exit, index=idx)
    entries_short = pd.Series(short_entry, index=idx)
    exits_short = pd.Series(short_exit, index=idx)

    return entries_long, exits_long, entries_short, exits_short