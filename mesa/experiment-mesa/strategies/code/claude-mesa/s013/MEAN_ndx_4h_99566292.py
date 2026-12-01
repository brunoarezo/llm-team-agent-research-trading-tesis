import pandas as pd
import numpy as np

PARAM_SPACE = {
    "bar_sel": (4, 20, "int"),
    "q_down": (0.05, 0.60, "float"),
    "w_q": (30, 300, "int"),
    "hold_bars": (1, 8, "int"),
}


def _effective_hour(bar_sel):
    # Las barras de 4h solo caen en horas multiplo de 4 (0,4,8,12,16,20).
    # Redondeamos hacia abajo al multiplo de 4 mas cercano para que
    # cualquier entero del parametro mapee a una hora de broker real.
    bh = int(bar_sel) - (int(bar_sel) % 4)
    if bh < 0:
        bh = 0
    if bh > 20:
        bh = 20
    return bh


def indicators(df, bar_sel, q_down, w_q, hold_bars):
    close = df["close"]
    ret = np.log(close / close.shift(1))

    hour = df.index.hour
    eff_hour = _effective_hour(bar_sel)
    # La barra de las 00:00 nunca es la hora disparadora.
    mask_hour_arr = (hour == eff_hour) & (eff_hour != 0)
    mask_hour = pd.Series(mask_hour_arr, index=df.index)

    percentile = pd.Series(np.nan, index=df.index)

    if eff_hour != 0 and mask_hour.any():
        hour_positions = np.where(mask_hour.values)[0]
        hour_rets = ret.values[hour_positions]
        n_hour = len(hour_rets)
        w = int(w_q)

        perc_vals = np.full(n_hour, np.nan)
        for k in range(w, n_hour):
            # Solo ocurrencias PREVIAS ya cerradas de la misma hora de reloj.
            window = hour_rets[k - w:k]
            cur = hour_rets[k]
            valid = ~np.isnan(window)
            if valid.sum() > 0 and not np.isnan(cur):
                perc_vals[k] = np.mean(window[valid] < cur)

        percentile.iloc[hour_positions] = perc_vals

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["percentile"] = percentile
    out["mask_hour"] = mask_hour.astype(float)
    return out


def generate_signals(df, bar_sel, q_down, w_q, hold_bars):
    ind = indicators(df, bar_sel, q_down, w_q, hold_bars)
    percentile = ind["percentile"]
    mask_hour = ind["mask_hour"].astype(bool)

    # Piso de exclusion de cola extrema: constante 0.02, no parametro.
    EXTREME_FLOOR = 0.02

    entries = mask_hour & (percentile <= q_down) & (percentile >= EXTREME_FLOOR)
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    hour_arr = df.index.hour
    operable_arr = hour_arr != 0  # todo bar distinta de la de medianoche

    n = len(df)
    entry_positions = np.where(entries.values)[0]
    hb = int(hold_bars)

    for i in entry_positions:
        count = 0
        j = i + 1
        exit_pos = None
        while j < n:
            if operable_arr[j]:
                count += 1
                if count == hb:
                    exit_pos = j
                    break
            j += 1
        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits