import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_mult": (1.0, 3.0, "float"),
    "vol_n": (6, 26, "int"),
    "hold_bars": (3, 20, "int"),
    "k_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _weekly_prev_return_and_range(df):
    # Construye, sin usar información futura, dos series alineadas a cada
    # barra de 4h: el retorno de la semana calendario ANTERIOR completa y el
    # rango realizado (high-low acumulado) de esa misma semana anterior.
    idx = df.index
    iso = idx.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=idx)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Cierre de la última barra completa de cada semana (conocido solo al
    # terminar esa semana, se usará desplazado a la semana siguiente).
    last_close_per_week = close.groupby(week_key).last()
    # Rango realizado de la semana: suma de (high-low) de cada barra de esa semana.
    bar_range = (high - low)
    range_per_week = bar_range.groupby(week_key).sum()

    week_order = last_close_per_week.index.to_series().reset_index(drop=True)
    # Retorno de la semana = cierre semana / cierre semana previa - 1
    close_arr = last_close_per_week.values
    prev_close_arr = np.concatenate(([np.nan], close_arr[:-1]))
    week_return = pd.Series(close_arr / prev_close_arr - 1.0, index=last_close_per_week.index)

    range_vals = range_per_week.values

    return week_key, week_return, range_per_week


def _weekly_features(df, vol_n):
    # Para cada barra devuelve: retorno de la semana calendario previa completa,
    # y mediana móvil de rango realizado sobre las `vol_n` semanas previas
    # (sin incluir la semana en curso), todo referido a información ya conocida.
    idx = df.index
    iso = idx.isocalendar()
    week_key_vals = (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).values
    week_key = pd.Series(week_key_vals, index=idx)

    close = df["close"]
    rng = df["high"] - df["low"]

    last_close_per_week = close.groupby(week_key).last()
    range_per_week = rng.groupby(week_key).sum()

    weeks_sorted = last_close_per_week.index.to_numpy()
    close_vals = last_close_per_week.to_numpy()
    range_vals = range_per_week.reindex(last_close_per_week.index).to_numpy()

    prev_close = np.concatenate(([np.nan], close_vals[:-1]))
    week_ret = close_vals / prev_close - 1.0

    # Mediana móvil de rango de las `vol_n` semanas ANTERIORES a cada semana
    # (excluyendo la semana actual), calculada solo con datos ya cerrados.
    range_series = pd.Series(range_vals, index=weeks_sorted)
    median_prior_range = range_series.shift(1).rolling(window=vol_n, min_periods=vol_n).median()

    week_ret_series = pd.Series(week_ret, index=weeks_sorted)

    # Estas series están indexadas por semana previa: para usarlas en la
    # semana actual (barras de la semana X), necesitamos el valor de la
    # semana X-1 (retorno) y la mediana de rango calculada hasta X-1.
    # Construimos un mapeo semana -> features de la semana ANTERIOR.
    week_ret_shifted = week_ret_series.shift(1)  # valor = retorno de la semana anterior a 'weeks_sorted'
    range_prev_week = range_series.shift(1)  # rango realizado de la semana inmediatamente anterior
    median_range_for_prev = median_prior_range.shift(1)  # mediana de rango hasta la semana anterior a la anterior... 

    # Simplificamos: queremos, para la semana actual W, el retorno de W-1 y
    # el rango realizado de W-1 comparado con la mediana de rango de las
    # `vol_n` semanas previas a W-1 (sin incluir W-1).
    prev_week_return = week_ret_series.shift(1)
    prev_week_range = range_series.shift(1)
    median_before_prev_week = range_series.shift(2).rolling(window=vol_n, min_periods=vol_n).median()

    feat_df = pd.DataFrame({
        "prev_week_return": prev_week_return,
        "prev_week_range": prev_week_range,
        "median_range_vol_n": median_before_prev_week,
    }, index=weeks_sorted)

    # Mapear cada barra a las features de su semana.
    mapped = feat_df.reindex(week_key.values)
    mapped.index = idx

    return week_key, mapped


def indicators(df, vol_mult, vol_n, hold_bars, k_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_key, feat = _weekly_features(df, vol_n)

    prev_week_return = feat["prev_week_return"]
    prev_week_range = feat["prev_week_range"]
    median_range = feat["median_range_vol_n"]
    vol_ratio = prev_week_range / median_range

    # ATR clásico (Wilder simplificado) sobre atr_n barras, solo con datos pasados.
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Marca de "primera barra completa del día hábil que abre la semana"
    # (día de la semana mínimo presente dentro de cada semana calendario).
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    week_key_series = pd.Series(week_key.values, index=idx)
    first_dow_of_week = dow.groupby(week_key_series).transform("min")
    is_week_open_candidate = dow == first_dow_of_week
    # Primera barra de esas dentro de la semana.
    is_first_bar_of_week = is_week_open_candidate & (
        is_week_open_candidate.groupby(week_key_series).cumsum() == 1
    )

    out = pd.DataFrame({
        "prev_week_return": prev_week_return,
        "prev_week_range": prev_week_range,
        "median_range_vol_n": median_range,
        "vol_ratio": vol_ratio,
        "atr": atr,
        "is_first_bar_of_week": is_first_bar_of_week.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, vol_mult, vol_n, hold_bars, k_atr, atr_n):
    ind = indicators(df, vol_mult=vol_mult, vol_n=vol_n, hold_bars=hold_bars,
                      k_atr=k_atr, atr_n=atr_n)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_bar = ind["is_first_bar_of_week"] > 0.5
    prev_week_return = ind["prev_week_return"]
    vol_ratio = ind["vol_ratio"]

    entry_condition = (
        is_first_bar
        & (prev_week_return > 0)
        & (vol_ratio < vol_mult)
        & prev_week_return.notna()
        & vol_ratio.notna()
    )

    entries.loc[entry_condition] = True

    pos = np.asarray(entries.values)
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exit_flags = np.zeros(n, dtype=bool)

    entry_idxs = np.flatnonzero(pos)
    in_position = False
    entry_pos = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if pos[i]:
                in_position = True
                entry_pos = i
                entry_price = close_arr[i]
        else:
            bars_held = i - entry_pos
            stop_level = entry_price - k_atr * atr_arr[entry_pos] if not math.isnan(atr_arr[entry_pos]) else -np.inf
            hit_time_exit = bars_held >= hold_bars
            hit_stop = close_arr[i] < stop_level if not math.isnan(stop_level) else False
            if hit_time_exit or hit_stop:
                exit_flags[i] = True
                in_position = False
                entry_pos = -1
                entry_price = np.nan

    exits = pd.Series(exit_flags, index=df.index)

    return entries, exits