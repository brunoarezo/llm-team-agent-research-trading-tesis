import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dow_entry": (0, 2, "int"),        # 0=lunes, 1=martes, 2=miercoles
    "lookback": (10, 45, "int"),       # semanas para la mediana de volumen
    "vol_quantile": (0.35, 0.65, "float"),  # umbral relativo de volumen bajo
    "hold_bars": (4, 20, "int"),       # barras en posicion
    "max_hold_extra": (0, 8, "int"),   # margen extra antes de forzar cierre por "dia siguiente"
}


def _hour_relative_volume(df, lookback):
    # Para cada barra, compara su volumen contra la mediana del volumen
    # observado en esa misma hora del dia y ese mismo dia de la semana,
    # usando solo semanas anteriores (ventana de lookback semanas), sin
    # mirar la barra actual ni el futuro.
    hour = df.index.hour
    dow = df.index.dayofweek
    key = pd.Series(dow * 100 + hour, index=df.index)

    vol = df["volume"]
    rel = pd.Series(index=df.index, dtype=float)

    # Para evitar loops lentos sobre grupos, construimos la mediana movil
    # por grupo (dow,hour) sobre las ultimas `lookback` observaciones
    # anteriores a la barra actual (shift(1) para no incluir la barra actual).
    grouped = vol.groupby(key)
    median_prev = grouped.transform(
        lambda s: s.shift(1).rolling(window=lookback, min_periods=max(4, lookback // 4)).median()
    )
    rel = vol / median_prev
    return rel, median_prev


def indicators(df, dow_entry, lookback, vol_quantile, hold_bars, max_hold_extra):
    rel_vol, median_prev = _hour_relative_volume(df, lookback)

    out = pd.DataFrame(index=df.index)
    out["dow"] = df.index.dayofweek
    out["hour"] = df.index.hour
    out["volume"] = df["volume"]
    out["median_hour_volume"] = median_prev
    out["rel_volume"] = rel_vol
    return out


def generate_signals(df, dow_entry, lookback, vol_quantile, hold_bars, max_hold_extra):
    ind = indicators(df, dow_entry, lookback, vol_quantile, hold_bars, max_hold_extra)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = ind["dow"].values
    rel_vol = ind["rel_volume"].values

    # Umbral dinamico: percentil `vol_quantile` de la propia serie de rel_volume
    # (calculado solo con datos hasta cada punto, mediante expanding quantile)
    rel_series = pd.Series(rel_vol, index=df.index)
    dyn_threshold = rel_series.expanding(min_periods=lookback).quantile(vol_quantile)

    valid_hour = rel_series.notna() & dyn_threshold.notna()
    is_entry_dow = (dow == dow_entry)
    low_volume_cond = rel_series <= dyn_threshold

    entry_mask = is_entry_dow & valid_hour & low_volume_cond
    entries.loc[entry_mask] = True

    entry_idx_positions = np.where(entry_mask.values)[0]

    max_hold = hold_bars + max_hold_extra
    day_arr = df.index.dayofyear.values if hasattr(df.index, "dayofyear") else None
    date_arr = df.index.date

    for pos in entry_idx_positions:
        entry_day = date_arr[pos]
        exit_pos = None
        for offset in range(1, max_hold + 1):
            cand = pos + offset
            if cand >= n:
                exit_pos = n - 1
                break
            # salida por tiempo minimo cumplido
            if offset >= hold_bars:
                exit_pos = cand
                break
            # salida al cambiar de dia (cierre del dia siguiente al de entrada)
            if date_arr[cand] != entry_day and offset >= 1:
                # solo forzar si ya paso al menos un dia completo distinto
                days_passed = (date_arr[cand] - entry_day).days if hasattr(date_arr[cand] - entry_day, "days") else 1
                if days_passed >= 1:
                    exit_pos = cand
        if exit_pos is None:
            exit_pos = min(pos + max_hold, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits