import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_d": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.2, 1.5, "float"),
    "hold_max": (2, 12, "int"),
}


def _overlap_mask(index):
    # Solape americano en CET: 15:30 a 17:30 (barras 1h -> horas 15,16,17)
    hours = index.hour
    return (hours >= 15) & (hours <= 17)


def _anchor_return(df, in_overlap):
    # Retorno acumulado desde el cierre de la barra previa al inicio del solape,
    # reiniciado cada día. La barra de anclaje es la última barra fuera del
    # solape (o la primera del solape si no hay barra previa ese día).
    dates = df.index.normalize()
    close = df["close"]

    anchor_price = pd.Series(index=df.index, dtype=float)
    last_pre_overlap_close = np.nan
    current_day = None

    anchor_vals = np.full(len(df), np.nan)
    closes = close.values
    in_ov = in_overlap.values
    day_vals = dates.values

    for i in range(len(df)):
        if day_vals[i] != current_day:
            current_day = day_vals[i]
            last_pre_overlap_close = np.nan
        if in_ov[i]:
            if np.isnan(last_pre_overlap_close):
                # no hubo barra previa fuera de solape este día: usa el propio
                # precio de esta barra como ancla (retorno = 0 en su primera barra)
                last_pre_overlap_close = closes[i]
        else:
            last_pre_overlap_close = closes[i]
        anchor_vals[i] = last_pre_overlap_close

    anchor_price = pd.Series(anchor_vals, index=df.index)
    ret_acum = np.log(close / anchor_price)
    return ret_acum


def indicators(df_a, df_b, lookback_d, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    in_overlap = _overlap_mask(idx)
    in_overlap = pd.Series(in_overlap, index=idx)

    ret_a = _anchor_return(df_a, in_overlap)
    ret_b = _anchor_return(df_b, in_overlap)

    spread = ret_a - ret_b

    # Desviación típica intradía del spread en la misma hora del día,
    # usando solo barras pasadas (excluye el día actual) dentro del solape.
    hours = idx.hour
    spread_df = pd.DataFrame({"spread": spread.values, "hour": hours}, index=idx)

    std_vals = np.full(len(idx), np.nan)
    spread_vals = spread.values
    hour_vals = hours

    # Para cada hora del solape, construir la serie histórica del spread
    # en esa hora y calcular una std móvil (rolling, solo pasado) sobre
    # los últimos lookback_d valores previos (excluyendo el actual).
    unique_hours = np.unique(hour_vals[in_overlap.values])
    for h in unique_hours:
        h_mask = hour_vals == h
        h_positions = np.where(h_mask)[0]
        h_spread = pd.Series(spread_vals[h_positions])
        # std usando solo datos estrictamente anteriores (shift(1))
        rolling_std = h_spread.shift(1).rolling(window=lookback_d, min_periods=max(5, lookback_d // 3)).std()
        std_vals[h_positions] = rolling_std.values

    std_series = pd.Series(std_vals, index=idx)
    z = spread / std_series.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["ret_acum_a"] = ret_a
    out["ret_acum_b"] = ret_b
    out["spread"] = spread
    out["spread_std"] = std_series
    out["z"] = z
    out["in_overlap"] = in_overlap
    out["date"] = idx.normalize()
    return out


def generate_signals(df_a, df_b, lookback_d, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback_d, z_entry, z_exit, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].values
    in_overlap = ind["in_overlap"].values
    dates = ind["date"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    entry_day = None

    for i in range(n):
        zi = z[i]
        valid = not np.isnan(zi)
        overlap_i = in_overlap[i]

        # Gestión de salidas primero (si hay posición abierta)
        if position != 0:
            bars_in_pos += 1
            changed_day = entry_day is not None and dates[i] != entry_day
            should_exit = False

            if valid and abs(zi) < z_exit:
                should_exit = True
            if changed_day:
                should_exit = True
            if bars_in_pos >= hold_max:
                should_exit = True
            if not overlap_i:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0
                entry_day = None

        # Evaluar entrada solo si estamos flat tras la gestión de salida
        if position == 0 and valid and overlap_i:
            if zi < -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
                entry_day = dates[i]
            elif zi > z_entry:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0
                entry_day = dates[i]

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short