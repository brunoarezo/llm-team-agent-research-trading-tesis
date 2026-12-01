import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d_min": (0.3, 1.5, "float"),
    "prev_floor": (0.0, 0.8, "float"),
    "hold_max": (2, 8, "int"),
}


def _daily_components(df):
    """Construye, sin usar nunca información futura, las series diarias
    O[d], scale[d], C[d] y cscale[d]."""
    close = df["close"]
    r = np.log(close / close.shift(1))

    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)

    is_hour8 = hour == 8
    morning_mask = hour.isin([0, 4, 8])
    evening_mask = hour.isin([12, 16, 20])

    morning_r = r.where(morning_mask)
    evening_r = r.where(evening_mask)

    # Suma acumulada DENTRO del día, solo de las barras 0,4,8 -> al llegar a
    # la barra de hora 8 el acumulado es exactamente O[d]; en hora 0 y 4 solo
    # contiene lo ya ocurrido ese mismo día (no hay fuga hacia adelante).
    O_cum = morning_r.groupby(date).cumsum()
    O_full_at_h8 = O_cum.where(is_hour8)
    # Un único valor no-nulo por día (el de la barra de hora 8).
    o_by_day = O_full_at_h8.groupby(date).mean()

    # Suma completa de las barras 12,16,20 de cada día (día ya cerrado).
    evening_full_by_day = evening_r.groupby(date).sum(min_count=1)

    # scale[d] = media(|O|) de los 40 días ANTERIORES a d (shift(1) excluye
    # el propio día d antes de promediar).
    scale_by_day = o_by_day.abs().shift(1).rolling(40, min_periods=40).mean()

    # C[d] = suma de las barras 12,16,20 del día d-1 -> desplazar una fila
    # (un día de calendario de mercado) la serie diaria de tarde.
    C_by_day = evening_full_by_day.shift(1)

    # cscale[d] = media(|C|) de los 40 días anteriores a d.
    cscale_by_day = C_by_day.abs().shift(1).rolling(40, min_periods=40).mean()

    return {
        "hour": hour,
        "date": date,
        "is_hour8": is_hour8,
        "o_by_day": o_by_day,
        "scale_by_day": scale_by_day,
        "C_by_day": C_by_day,
        "cscale_by_day": cscale_by_day,
    }


def _place_at_hour8_then_ffill(daily_series, date_per_bar, is_hour8, bar_index):
    """Coloca el valor diario únicamente en la barra de hora 8 del día al
    que pertenece, y propaga ese valor SOLO hacia adelante (ffill). Antes de
    esa barra de hora 8, el valor visible sigue siendo el del día anterior:
    nunca se usa información que todavía no ocurrió."""
    mapped = daily_series.reindex(date_per_bar.values)
    mapped.index = bar_index
    masked = mapped.where(is_hour8)
    return masked.ffill()


def indicators(df, d_min, prev_floor, hold_max):
    comp = _daily_components(df)
    idx = df.index
    date = comp["date"]
    is_hour8 = comp["is_hour8"]

    O_bar = _place_at_hour8_then_ffill(comp["o_by_day"], date, is_hour8, idx)
    scale_bar = _place_at_hour8_then_ffill(comp["scale_by_day"], date, is_hour8, idx)
    C_bar = _place_at_hour8_then_ffill(comp["C_by_day"], date, is_hour8, idx)
    cscale_bar = _place_at_hour8_then_ffill(comp["cscale_by_day"], date, is_hour8, idx)

    roll_mean_12 = df["close"].rolling(12, min_periods=12).mean().shift(1)

    out = pd.DataFrame(index=idx)
    out["O"] = O_bar
    out["scale"] = scale_bar
    out["C"] = C_bar
    out["cscale"] = cscale_bar
    out["roll_mean_12"] = roll_mean_12
    out["entry_threshold"] = -d_min * scale_bar
    out["prev_threshold"] = -prev_floor * cscale_bar
    out["hour"] = comp["hour"]
    # hold_max no altera los indicadores continuos, solo la regla de salida.
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, d_min, prev_floor, hold_max):
    ind = indicators(df, d_min, prev_floor, hold_max)

    hour = ind["hour"].values
    O = ind["O"].values
    scale = ind["scale"].values
    C = ind["C"].values
    cscale = ind["cscale"].values
    roll_mean_12 = ind["roll_mean_12"].values
    close = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    pending_exit = False

    for i in range(n):
        h = hour[i]
        operable = h != 0

        if not in_position:
            if h == 8 and not (
                np.isnan(O[i]) or np.isnan(scale[i]) or np.isnan(C[i]) or np.isnan(cscale[i])
            ):
                cond_a = O[i] < -d_min * scale[i]
                cond_b = C[i] > -prev_floor * cscale[i]
                if cond_a and cond_b:
                    entries[i] = True
                    in_position = True
                    entry_i = i
            continue

        # en posición
        if pending_exit:
            if operable:
                exits[i] = True
                in_position = False
                entry_i = -1
                pending_exit = False
            continue

        bars_since = i - entry_i
        cond_time = bars_since >= hold_max
        cond_price = (not np.isnan(roll_mean_12[i])) and (close[i] >= roll_mean_12[i])

        if cond_time or cond_price:
            if operable:
                exits[i] = True
                in_position = False
                entry_i = -1
            else:
                pending_exit = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s