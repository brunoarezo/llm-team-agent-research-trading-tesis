import pandas as pd
import numpy as np
import math

# --- Constantes estructurales de sesión (no son parámetros libres: definen
#     la geometría del día, no un umbral de la tesis) ---
ASIA_INI_HOUR = 0.0    # inicio sesión asiática (hora del índice)
ASIA_FIN_HOUR = 8.0    # fin sesión asiática / apertura de Londres
NYC_CLOSE_HOUR = 21.0  # cierre de la sesión de Nueva York
UPPER_THIRD = 2.0 / 3.0  # "tercio superior del rango" de la propia barra

PARAM_SPACE = {
    "ventana_h": (2.0, 8.0, "float"),
    "brk": (0.0, 0.4, "float"),
    "r_max": (0.5, 2.0, "float"),
    "tgt_r": (0.5, 4.0, "float"),
    "hold_max": (4, 40, "int"),
}


def _session_hour(index):
    return index.hour + index.minute / 60.0 + index.second / 3600.0


def indicators(df, ventana_h, brk, r_max, tgt_r, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = _session_hour(df.index)
    date = df.index.normalize()

    asia_mask = (hour >= ASIA_INI_HOUR) & (hour < ASIA_FIN_HOUR)
    in_window = ((hour >= ASIA_FIN_HOUR) & (hour < ASIA_FIN_HOUR + ventana_h)).astype(float)

    # Máximo/mínimo asiático conocidos solo tras cerrar la última barra
    # asiática del día: se calculan sobre barras asiáticas cerradas y se
    # ocultan (NaN) mientras la sesión asiática sigue en curso.
    asia_high_only = high.where(asia_mask)
    asia_low_only = low.where(asia_mask)

    high_a_full = asia_high_only.groupby(date).transform("max")
    low_a_full = asia_low_only.groupby(date).transform("min")

    high_a = high_a_full.where(~asia_mask)
    low_a = low_a_full.where(~asia_mask)

    R = high_a - low_a

    # Un valor de R por día calendario, para construir la media de 20 días
    # usando solo noches PASADAS (shift(1) excluye la noche actual).
    day_high = high.where(asia_mask).groupby(date).max()
    day_low = low.where(asia_mask).groupby(date).min()
    day_R = day_high - day_low
    day_R_avg20 = day_R.shift(1).rolling(20, min_periods=5).mean()

    date_series = pd.Series(date, index=df.index)
    R_avg20 = date_series.map(day_R_avg20)

    rng_safe = (high - low).replace(0, np.nan)
    close_pos = ((close - low) / rng_safe).fillna(0.5)

    R_safe = R.replace(0, np.nan)
    dist_r = (close - high_a) / R_safe

    target_price = high_a + tgt_r * R

    out = pd.DataFrame(
        {
            "high_a": high_a,
            "low_a": low_a,
            "R": R,
            "R_avg20": R_avg20,
            "close_pos": close_pos,
            "dist_r": dist_r,
            "in_window": in_window,
            "target_price": target_price,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_h, brk, r_max, tgt_r, hold_max):
    ind = indicators(df, ventana_h, brk, r_max, tgt_r, hold_max)

    close = df["close"]
    high = df["high"]
    open_ = df["open"]
    hour = _session_hour(df.index)
    date = df.index.normalize()

    high_a = ind["high_a"]
    R = ind["R"]
    R_avg20 = ind["R_avg20"]
    close_pos = ind["close_pos"]
    in_window = ind["in_window"] > 0.5

    valid = high_a.notna() & R.notna() & (R > 0) & R_avg20.notna()

    cond_breakout = valid & ((close - high_a) >= brk * R)          # ruptura materializada al cierre
    cond_narrow = valid & (R < R_avg20 * r_max)                    # noche asiática estrecha
    cond_close_pos = close_pos >= UPPER_THIRD                      # desplazamiento sostenido hasta el cierre

    signal_bar = (in_window & cond_breakout & cond_narrow & cond_close_pos).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max_int = int(round(hold_max))

    sig_vals = signal_bar.values
    close_vals = close.values
    high_vals = high.values
    open_vals = open_.values
    high_a_vals = high_a.values
    R_vals = R.values
    hour_vals = hour.values
    date_vals = date.values

    in_pos = False
    entry_price = 0.0
    entry_R = 0.0
    stop_level = 0.0
    entry_bar = -1
    entry_date = None

    for i in range(1, n):
        if not in_pos:
            if sig_vals[i - 1]:
                entries.iloc[i] = True
                in_pos = True
                entry_price = open_vals[i]
                entry_R = R_vals[i - 1]
                stop_level = high_a_vals[i - 1]  # nivel que debe seguir sosteniendo
                entry_bar = i
                entry_date = date_vals[i]
        else:
            bars_held = i - entry_bar
            cond_stop = close_vals[i] < stop_level
            cond_target = high_vals[i] >= entry_price + tgt_r * entry_R
            cond_hold = bars_held >= hold_max_int
            same_day = date_vals[i] == entry_date
            cond_session = same_day and (hour_vals[i] >= NYC_CLOSE_HOUR)
            cond_day_change = not same_day  # salvaguarda: nunca cruzar de día en posición

            if cond_stop or cond_target or cond_hold or cond_session or cond_day_change:
                exits.iloc[i] = True
                in_pos = False
                entry_bar = -1
                entry_date = None

    return entries, exits