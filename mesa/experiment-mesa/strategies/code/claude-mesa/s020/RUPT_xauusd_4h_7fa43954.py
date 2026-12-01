import numpy as np
import pandas as pd

PARAM_SPACE = {
    "break_pct": (0.02, 0.6, "float"),
    "hold_bars": (3, 32, "int"),
    "trail_bars": (2, 20, "int"),
}


def indicators(df, break_pct, hold_bars, trail_bars):
    idx = df.index
    hour = idx.hour
    day = idx.normalize()

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- pre_high: max(high de la barra 04:00, high de la barra 08:00) de la MISMA jornada ---
    h4 = pd.Series(np.where(hour == 4, high.values, np.nan), index=idx)
    h8 = pd.Series(np.where(hour == 8, high.values, np.nan), index=idx)
    grp = pd.DataFrame({"day": day, "h4": h4, "h8": h8})
    # ffill dentro de cada jornada: dado que el índice está ordenado cronológicamente,
    # esto solo propaga valores de barras YA CERRADAS anteriores dentro del mismo día.
    h4_ff = grp.groupby("day")["h4"].ffill()
    h8_ff = grp.groupby("day")["h8"].ffill()
    pre_high = pd.concat([h4_ff, h8_ff], axis=1).max(axis=1)
    # La propia barra 04:00/08:00 no debe exponer su pre_high (solo se usa en la barra de las 12:00)
    pre_high = pre_high.where(hour != 4).where(hour != 8)

    # --- punto medio de la barra (usado solo en la barra de entrada 12:00) ---
    mid = (high + low) / 2.0

    # --- mínimo móvil de cierres de barras CERRADAS con hora != 0, excluyendo la barra actual ---
    non_mid_mask = hour != 0
    close_non_mid = close.where(non_mid_mask).dropna()
    trail_min_sub = close_non_mid.rolling(int(trail_bars), min_periods=int(trail_bars)).min().shift(1)
    trail_min = trail_min_sub.reindex(idx).ffill()

    out = pd.DataFrame(
        {
            "pre_high": pre_high,
            "mid": mid,
            "trail_min": trail_min,
        },
        index=idx,
    )
    return out


def generate_signals(df, break_pct, hold_bars, trail_bars):
    ind = indicators(df, break_pct, hold_bars, trail_bars)

    n = len(df)
    idx = df.index
    hour = idx.hour

    close = df["close"].to_numpy(dtype=float)
    pre_high_vals = ind["pre_high"].to_numpy(dtype=float)
    mid_vals = ind["mid"].to_numpy(dtype=float)
    trail_min_vals = ind["trail_min"].to_numpy(dtype=float)
    hour_arr = np.asarray(hour)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    trade_pre_high = np.nan
    pending_exit = False

    hold_bars = int(hold_bars)

    for i in range(n):
        h = hour_arr[i]

        if in_pos:
            if pending_exit:
                # condición disparada en la barra de las 00:00: se ejecuta en esta barra (04:00)
                exits[i] = True
                in_pos = False
                pending_exit = False
                continue

            bars_since = i - entry_i
            cond_a = bars_since >= hold_bars
            cond_b = (not np.isnan(trail_min_vals[i])) and (close[i] < trail_min_vals[i])
            cond_c = (not np.isnan(trade_pre_high)) and (close[i] < trade_pre_high)
            triggered = cond_a or cond_b or cond_c

            if triggered:
                if h != 0:
                    exits[i] = True
                    in_pos = False
                else:
                    pending_exit = True
        else:
            if h == 12:
                ph = pre_high_vals[i]
                if not np.isnan(ph):
                    threshold = ph * (1.0 + break_pct / 100.0)
                    if close[i] >= threshold and close[i] > mid_vals[i]:
                        entries[i] = True
                        in_pos = True
                        entry_i = i
                        trade_pre_high = ph

    entries_s = pd.Series(entries, index=idx, dtype=bool)
    exits_s = pd.Series(exits, index=idx, dtype=bool)
    return entries_s, exits_s