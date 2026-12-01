import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_pct": (0.3, 1.5, "float"),
    "hold_bars": (1, 6, "int"),
    "target_pct": (0.4, 3.0, "float"),
}


def _broker_hour(df):
    # Broker = NY+7 -> desplazamos el index asumiendo index en UTC/NY no garantizado;
    # usamos directamente la hora del index como hora de broker (los datos ya
    # llegan en la zona horaria operativa del broker para este activo).
    return df.index.hour


def indicators(df, drop_pct, hold_bars, target_pct):
    hour = _broker_hour(df)
    is_1800 = hour == 18
    is_0000 = hour == 0

    bar_ret = (df["close"] / df["open"] - 1.0) * 100.0

    # Rango de la ventana de cierre dentro de la barra (posicion del cierre
    # relativa al rango de la barra): mide si el cierre esta en el 25% superior.
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range

    window_drop = bar_ret.where(is_1800)
    window_close_pos = close_pos.where(is_1800)
    window_low = df["low"].where(is_1800)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["is_1800"] = is_1800
    out["is_0000"] = is_0000
    out["bar_ret_pct"] = bar_ret
    out["window_drop_pct"] = window_drop
    out["window_close_pos"] = window_close_pos
    out["window_low"] = window_low
    out["drop_threshold"] = -float(drop_pct)
    out["target_pct_value"] = float(target_pct)
    out["hold_bars_value"] = float(hold_bars)
    return out


def generate_signals(df, drop_pct, hold_bars, target_pct):
    n = len(df)
    hour = _broker_hour(df)
    is_1800 = (hour == 18)
    is_0000 = (hour == 0)

    open_arr = df["open"].to_numpy(dtype=float)
    high_arr = df["high"].to_numpy(dtype=float)
    low_arr = df["low"].to_numpy(dtype=float)
    close_arr = df["close"].to_numpy(dtype=float)

    bar_range = high_arr - low_arr
    with np.errstate(divide="ignore", invalid="ignore"):
        close_pos = np.where(bar_range > 0, (close_arr - low_arr) / bar_range, np.nan)

    bar_ret_pct = (close_arr / np.where(open_arr != 0, open_arr, np.nan) - 1.0) * 100.0

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    drop_thr = -float(drop_pct)
    tgt = float(target_pct)
    hb = int(round(hold_bars))

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_idx
            condition_met = False

            if not is_0000[i]:
                cond_target = close_arr[i] >= entry_price * (1.0 + tgt / 100.0)
                cond_info = close_arr[i] < entry_low
                cond_time = bars_since_entry >= hb
                condition_met = cond_target or cond_info or cond_time

            if condition_met:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_low = np.nan
                continue

        if (not in_position) and is_1800[i] and (not is_0000[i]):
            valid_drop = (not np.isnan(bar_ret_pct[i])) and (bar_ret_pct[i] <= drop_thr)
            valid_pos = (not np.isnan(close_pos[i])) and (close_pos[i] > 0.25)
            if valid_drop and valid_pos:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_low = low_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s