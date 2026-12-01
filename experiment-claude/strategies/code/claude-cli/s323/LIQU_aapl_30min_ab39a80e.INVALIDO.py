import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k1": (0.3, 2.5, "float"),
    "q_tick": (1.0, 3.0, "float"),
    "n_vol": (10, 40, "int"),
    "hold_bars": (1, 8, "int"),
}


def _first_bar_mask(df):
    # Marca las barras que son la primera barra de sesion regular de cada dia.
    day = df.index.normalize()
    is_new_day = day != day.shift(1)
    is_new_day.iloc[0] = True
    return is_new_day


def _bar_index_in_day(df):
    day = df.index.normalize()
    grp = day.groupby(day)
    pos = np.zeros(len(df), dtype=int)
    counter = {}
    days = day.values
    for i in range(len(df)):
        d = days[i]
        counter[d] = counter.get(d, -1) + 1
        pos[i] = counter[d]
    return pd.Series(pos, index=df.index)


def indicators(df, k1, q_tick, n_vol, hold_bars):
    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    first_mask = _first_bar_mask(df)
    bar_pos = _bar_index_in_day(df)

    bar_return = (close / open_ - 1.0)

    # Serie de retornos de primera barra, solo definida en las primeras barras.
    first_bar_return = bar_return.where(first_mask)
    first_bar_volume = volume.where(first_mask)

    # Rellenar hacia adelante los valores de primera barra para poder usar
    # rolling sobre "sesiones anteriores" sin mirar al futuro: usamos solo
    # observaciones ya cerradas (ffill despues de shift(1) sobre la serie
    # comprimida de primeras barras).
    fb_ret_only = first_bar_return.dropna()
    fb_vol_only = first_bar_volume.dropna()

    # Media/std y mediana usando solo sesiones PREVIAS (shift(1) antes del rolling)
    roll_std = fb_ret_only.shift(1).rolling(n_vol, min_periods=max(5, n_vol // 2)).std()
    roll_median_vol = fb_vol_only.shift(1).rolling(n_vol, min_periods=max(5, n_vol // 2)).median()

    # Reexpandir a la serie completa (ffill: el umbral calculado en la primera
    # barra del dia se mantiene disponible para el resto de barras del mismo dia,
    # pero solo se usa realmente en la propia primera barra).
    std_full = roll_std.reindex(df.index).ffill()
    median_vol_full = roll_median_vol.reindex(df.index).ffill()

    threshold_return = -k1 * std_full
    threshold_volume = q_tick * median_vol_full

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["bar_pos_in_day"] = bar_pos
    out["is_first_bar"] = first_mask.astype(int)
    out["threshold_return"] = threshold_return
    out["threshold_volume"] = threshold_volume
    out["day_open"] = open_.where(first_mask).reindex(df.index).ffill()
    return out


def generate_signals(df, k1, q_tick, n_vol, hold_bars):
    ind = indicators(df, k1, q_tick, n_vol, hold_bars)

    first_mask = ind["is_first_bar"] == 1
    bar_pos = ind["bar_pos_in_day"]
    day_open = ind["day_open"]
    close = df["close"]
    volume = df["volume"]

    cond_return = ind["bar_return"] < ind["threshold_return"]
    cond_volume = volume > ind["threshold_volume"]

    valid = ind["threshold_return"].notna() & ind["threshold_volume"].notna()

    entries = first_mask & cond_return & cond_volume & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    day = df.index.normalize()
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        current_day = day[pos]
        target_exit = pos + hold_bars
        # buscar cierre de sesion (ultima barra del dia) y recuperacion de apertura
        j = pos + 1
        exit_pos = None
        last_pos_of_day = pos
        while j < n and day[j] == current_day:
            last_pos_of_day = j
            if close.iloc[j] > day_open.iloc[j]:
                exit_pos = j
                break
            if j >= target_exit:
                exit_pos = j
                break
            j += 1
        if exit_pos is None:
            # se acabo la sesion antes de cumplir condiciones: salida forzada
            exit_pos = last_pos_of_day
        exits.iloc[exit_pos] = True

    return entries, exits