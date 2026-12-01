import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_dias": (10, 90, "int"),
    "n_horas": (1, 6, "int"),
    "tick_k": (0.3, 1.2, "float"),
    "hold_bars": (1, 8, "int"),
    "tp_atr": (0.5, 3.0, "float"),
}


def indicators(df, lookback_dias, n_horas, tick_k, hold_bars, tp_atr):
    hour = df.index.hour
    vol = df["volume"].astype(float)

    # Media expansiva del volumen de tics por hora, usando solo barras
    # anteriores a la actual (ventana de lookback_dias*24 horas como tope
    # máximo de barras consideradas, sin usar información futura).
    max_barras = max(lookback_dias * 24, 24)

    hour_avg_vol = pd.Series(index=df.index, dtype=float)
    for h in range(24):
        mask = hour == h
        serie_h = vol.where(mask)
        # media expansiva (shift(1) para excluir la barra actual) acotada
        # por max_barras observaciones pasadas de esa misma hora
        expanding_mean = (
            serie_h.shift(1)
            .rolling(window=max_barras, min_periods=1)
            .mean()
        )
        hour_avg_vol = hour_avg_vol.where(~mask, expanding_mean)

    hour_avg_vol = hour_avg_vol.ffill()

    # Ranking de actividad media por hora: para cada barra, cuántas horas
    # (de las 24) tienen una media histórica de volumen menor o igual a la
    # de la hora actual, usando solo el estado expansivo hasta ese punto.
    # Construimos una tabla hora -> última media conocida, actualizada
    # barra a barra de forma causal.
    last_known = {h: np.nan for h in range(24)}
    rank_pct = np.full(len(df), np.nan)
    hour_arr = hour.values
    avg_arr = hour_avg_vol.values
    for i in range(len(df)):
        h = hour_arr[i]
        # actualizar con el valor expansivo ya calculado (excluye barra actual)
        if not np.isnan(avg_arr[i]):
            last_known[h] = avg_arr[i]
        known_vals = [v for v in last_known.values() if not np.isnan(v)]
        if len(known_vals) >= 2 and not np.isnan(last_known[h]):
            cur = last_known[h]
            menores_o_iguales = sum(1 for v in known_vals if v <= cur)
            rank_pct[i] = menores_o_iguales / len(known_vals)
        else:
            rank_pct[i] = np.nan

    rank_pct = pd.Series(rank_pct, index=df.index)

    ratio_vol_hora = vol / hour_avg_vol.replace(0, np.nan)

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    concesion_precio = df["close"] < df["open"]

    out = pd.DataFrame(index=df.index)
    out["hour_avg_vol"] = hour_avg_vol
    out["rank_pct_actividad"] = rank_pct
    out["ratio_vol_hora"] = ratio_vol_hora
    out["atr14"] = atr14
    out["concesion_precio"] = concesion_precio.astype(float)
    return out


def generate_signals(df, lookback_dias, n_horas, tick_k, hold_bars, tp_atr):
    ind = indicators(df, lookback_dias, n_horas, tick_k, hold_bars, tp_atr)

    n_horas_frac = n_horas / 24.0

    es_hora_baja_actividad = ind["rank_pct_actividad"] <= n_horas_frac
    tick_bajo = ind["ratio_vol_hora"] < tick_k
    concesion = ind["concesion_precio"] > 0.5

    entries_raw = (
        es_hora_baja_actividad.fillna(False)
        & tick_bajo.fillna(False)
        & concesion.fillna(False)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].values
    high_arr = df["high"].values
    atr_arr = ind["atr14"].values
    entries_raw_arr = entries_raw.values

    in_position = False
    bars_in_pos = 0
    entry_open = np.nan
    tp_level = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            tp_hit = (not np.isnan(tp_level)) and (high_arr[i] >= tp_level)
            time_hit = bars_in_pos >= hold_bars
            if tp_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_open = np.nan
                tp_level = np.nan
            continue

        if entries_raw_arr[i] and not np.isnan(atr_arr[i]):
            entries.iloc[i] = True
            in_position = True
            bars_in_pos = 0
            entry_open = open_arr[i]
            tp_level = entry_open + tp_atr * atr_arr[i]

    return entries, exits