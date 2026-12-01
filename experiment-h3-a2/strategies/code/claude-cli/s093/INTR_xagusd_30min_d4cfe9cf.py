import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pre_bars": (2, 6, "int"),
    "min_drop": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, pre_bars, min_drop, atr_n, hold_bars, stop_atr):
    idx = df.index
    hour_fix = 12

    # ATR causal (usa solo información hasta la barra actual)
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # marca la barra cuyo cierre coincide con la hora de fijación de Londres
    is_fix_bar = pd.Series(idx.hour == hour_fix, index=idx)

    # retorno acumulado en la ventana previa a la fijación:
    # desde el cierre de (pre_bars+1) barras atrás hasta el cierre de la barra
    # anterior a la de fijación, evaluado únicamente en la barra de fijación.
    close = df["close"]
    pre_window_ret = close.shift(1) / close.shift(pre_bars + 1) - 1.0

    fix_drop = pd.Series(np.nan, index=idx)
    fix_drop[is_fix_bar] = pre_window_ret[is_fix_bar]
    # se mantiene válido solo en la barra de fijación; en el resto queda NaN
    # (no se propaga hacia adelante para no filtrar información futura)

    atr_at_fix = pd.Series(np.nan, index=idx)
    atr_at_fix[is_fix_bar] = atr[is_fix_bar]

    drop_threshold = -min_drop * atr_at_fix / close.where(is_fix_bar)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["is_fix_bar"] = is_fix_bar.astype(float)
    out["pre_window_ret"] = pre_window_ret
    out["fix_drop"] = fix_drop
    out["drop_threshold"] = drop_threshold
    return out


def generate_signals(df, pre_bars, min_drop, atr_n, hold_bars, stop_atr):
    idx = df.index
    ind = indicators(df, pre_bars, min_drop, atr_n, hold_bars, stop_atr)

    is_fix_bar = ind["is_fix_bar"].astype(bool)
    fix_drop = ind["fix_drop"]
    drop_threshold = ind["drop_threshold"]
    atr = ind["atr"]
    close = df["close"]

    condition_at_fix = is_fix_bar & fix_drop.notna() & (fix_drop < drop_threshold)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    n = len(idx)
    fix_positions = np.flatnonzero(condition_at_fix.to_numpy())

    in_position = False
    entry_pos = -1
    entry_price = np.nan
    stop_price = np.nan
    exit_target_pos = -1

    # recorremos barra a barra para gestionar entradas escalonadas,
    # stop de protección y salida temporal sin solapar posiciones
    condition_arr = condition_at_fix.to_numpy()
    atr_arr = atr.to_numpy()
    open_arr = df["open"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if in_position:
            hit_stop = low_arr[i] <= stop_price
            hit_time = i >= exit_target_pos
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_pos = -1
            continue

        # entrada en la apertura de la barra siguiente a la barra de fijación
        if i > 0 and condition_arr[i - 1] and not in_position:
            entry_price = open_arr[i]
            atr_val = atr_arr[i - 1]
            if not np.isnan(atr_val) and not np.isnan(entry_price):
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                stop_price = entry_price - stop_atr * atr_val
                exit_target_pos = i + hold_bars

    return entries, exits