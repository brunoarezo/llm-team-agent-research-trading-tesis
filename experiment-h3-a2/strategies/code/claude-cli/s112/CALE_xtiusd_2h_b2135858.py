import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 23, "int"),
    "k": (2, 8, "int"),
    "hold_bars": (6, 50, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_period": (10, 40, "int"),
}


def indicators(df, hora_entrada, k, hold_bars, tp_atr, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Marca de viernes y de la hora de cierre candidata (todo causal, basado en el timestamp de la barra)
    is_friday = pd.Series((df.index.dayofweek == 4).astype(int), index=df.index)
    hour_match = pd.Series((df.index.hour == hora_entrada).astype(int), index=df.index)

    # Todas las k+1 barras (actual + k previas) deben pertenecer a la sesión del viernes
    session_ok = is_friday.rolling(window=k + 1, min_periods=k + 1).min()

    # Retorno de las últimas k barras (shift hacia atrás, sin fuga de información)
    ret_k = close.pct_change(periods=k)

    # ATR de atr_period barras (true range causal con shift(1))
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["is_friday"] = is_friday
    out["hour_match"] = hour_match
    out["session_ok"] = session_ok
    out["ret_k"] = ret_k
    out["atr"] = atr
    out["hold_bars_param"] = hold_bars
    out["tp_atr_param"] = tp_atr
    return out


def generate_signals(df, hora_entrada, k, hold_bars, tp_atr, atr_period):
    ind = indicators(df, hora_entrada, k, hold_bars, tp_atr, atr_period)

    close = df["close"]
    n = len(df)

    session_ok = ind["session_ok"].fillna(0).astype(bool).to_numpy()
    hour_match = ind["hour_match"].astype(bool).to_numpy()
    ret_k = ind["ret_k"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    close_arr = close.to_numpy()

    # Condición de entrada: cierre de viernes en la ventana horaria, sesión completa
    # dentro del viernes, y descarga de inventario efectivamente en curso (retorno < 0)
    candidate = (
        hour_match
        & session_ok
        & (~np.isnan(ret_k))
        & (ret_k < 0)
        & (~np.isnan(atr_arr))
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    atr_at_entry = np.nan

    for i in range(n):
        if not in_position:
            if candidate[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                atr_at_entry = atr_arr[i]
        else:
            bars_held = i - entry_idx
            if entry_price != 0 and not np.isnan(entry_price):
                cum_ret = (close_arr[i] - entry_price) / entry_price
            else:
                cum_ret = 0.0

            if not np.isnan(atr_at_entry) and entry_price != 0:
                tp_threshold = tp_atr * (atr_at_entry / entry_price)
            else:
                tp_threshold = np.inf

            hit_tp = cum_ret >= tp_threshold
            time_out = bars_held >= hold_bars

            if time_out or hit_tp:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                atr_at_entry = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s