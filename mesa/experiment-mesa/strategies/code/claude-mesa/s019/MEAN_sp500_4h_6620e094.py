import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_days": (2, 10, "int"),
    "loc_min": (0.1, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
    "tp_mult": (0.3, 5.0, "float"),
    "sl_mult": (1.0, 10.0, "float"),
}

_VALID_HOURS = (4, 8, 12, 16, 20)


def indicators(df, n_days, loc_min, hold_bars, tp_mult, sl_mult):
    hour = pd.Series(df.index.hour, index=df.index)
    is_valid = hour.isin(_VALID_HOURS)

    # --- nivel(t): minimo de los low de horas validas de las n_days jornadas
    # completas inmediatamente anteriores a la jornada de t (jornada de t excluida) ---
    dates = pd.Series(df.index.date, index=df.index)
    valid_low = df["low"].where(is_valid)
    # minimo diario de low sobre barras validas, una fila por jornada
    daily_low_min = valid_low.groupby(dates).min()
    # para la jornada d, usamos el minimo de los n_days dias anteriores (shift(1)
    # excluye la propia jornada d, que todavia no esta completa en tiempo real)
    daily_level = daily_low_min.rolling(n_days, min_periods=n_days).min().shift(1)
    level = dates.map(daily_level)
    level.index = df.index

    # --- escala(t): media de (high-low)/close sobre las ultimas 60 barras
    # validas hasta t inclusive (solo usa el pasado de la propia subserie valida) ---
    range_pct = (df["high"] - df["low"]) / df["close"]
    range_pct_valid = range_pct[is_valid]
    scale_valid = range_pct_valid.rolling(60, min_periods=60).mean()
    scale = scale_valid.reindex(df.index, method="ffill")

    # --- posicion del cierre dentro del rango de la propia barra ---
    rng = df["high"] - df["low"]
    loc_ratio = (df["close"] - df["low"]) / rng
    loc_ratio = loc_ratio.where(rng > 0)

    out = pd.DataFrame(
        {
            "level": level,
            "scale": scale,
            "loc_ratio": loc_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_days, loc_min, hold_bars, tp_mult, sl_mult):
    ind = indicators(df, n_days, loc_min, hold_bars, tp_mult, sl_mult)

    hour_full = pd.Series(df.index.hour, index=df.index)
    is_valid_full = hour_full.isin(_VALID_HOURS)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sub_index = df.index[is_valid_full]
    if len(sub_index) == 0:
        return entries, exits

    sub_hour = hour_full.loc[sub_index].to_numpy()
    sub_low = df["low"].loc[sub_index].to_numpy()
    sub_high = df["high"].loc[sub_index].to_numpy()
    sub_close = df["close"].loc[sub_index].to_numpy()
    sub_level = ind["level"].loc[sub_index].to_numpy()
    sub_scale = ind["scale"].loc[sub_index].to_numpy()
    sub_loc = ind["loc_ratio"].loc[sub_index].to_numpy()

    n = len(sub_index)
    in_position = False
    target = np.nan
    stop = np.nan
    entry_pos = -1

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        h = sub_hour[i]
        c = sub_close[i]

        if in_position:
            bars_since = i - entry_pos
            if h in (4, 8, 12, 16):
                hit_stop = c <= stop
                hit_tp = c >= target
                if hit_stop or hit_tp:
                    exits_arr[i] = True
                    in_position = False
                    continue
                if bars_since >= hold_bars:
                    exits_arr[i] = True
                    in_position = False
                    continue
        else:
            if h in (12, 16):
                lvl = sub_level[i]
                scl = sub_scale[i]
                low_v = sub_low[i]
                high_v = sub_high[i]
                loc_v = sub_loc[i]
                if (
                    not np.isnan(lvl)
                    and not np.isnan(scl)
                    and not np.isnan(loc_v)
                    and high_v > low_v
                    and low_v < lvl
                    and loc_v >= loc_min
                ):
                    entries_arr[i] = True
                    in_position = True
                    target = c * (1.0 + tp_mult * scl)
                    stop = c * (1.0 - sl_mult * scl)
                    entry_pos = i

    entries.loc[sub_index] = entries_arr
    exits.loc[sub_index] = exits_arr

    return entries, exits