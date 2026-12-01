import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_gap": (0.3, 1.6, "float"),
    "n_vol": (15, 70, "int"),
    "n_trend": (50, 300, "int"),
    "hold_bars": (2, 6, "int"),
}


def _session_keys(df):
    return pd.Series(df.index.date, index=df.index)


def _first_bar_mask(day_keys):
    return day_keys != day_keys.shift(1)


def indicators(df, z_gap, n_vol, n_trend, hold_bars):
    close = df["close"]
    open_ = df["open"]

    day_keys = _session_keys(df)
    is_first_bar = _first_bar_mask(day_keys)

    # Última close de la sesión anterior, disponible en la primera barra del día actual.
    prev_day_last_close = close.where(is_first_bar.shift(1, fill_value=False))
    prev_day_last_close = prev_day_last_close.reindex(df.index).ffill().shift(1)
    # El valor relevante es el close del último bar del día anterior; lo propagamos
    # solo hasta que aparezca la primera barra del día siguiente.
    last_close_of_day = close.where(is_first_bar.shift(-1, fill_value=False) == False)
    # Enfoque robusto: para cada barra, el último close conocido de un día distinto al actual.
    last_close_prev_session = pd.Series(np.nan, index=df.index)
    prev_close_val = np.nan
    prev_day = None
    for i, (ts, dk) in enumerate(day_keys.items()):
        if prev_day is not None and dk != prev_day:
            prev_close_val = close.iloc[i - 1]
        last_close_prev_session.iloc[i] = prev_close_val
        prev_day = dk

    gap = open_ / last_close_prev_session - 1

    # Volatilidad de referencia: std de retornos diarios close-close de las últimas
    # n_vol sesiones ya cerradas. Se calcula sobre el close de la última barra de cada
    # día (solo con información de sesiones completas, sin usar la sesión en curso).
    daily_close = close.groupby(day_keys).last()
    daily_close_ret = daily_close.pct_change()
    daily_vol = daily_close_ret.rolling(n_vol, min_periods=n_vol).std()
    # daily_vol indexado por día; para usarlo en la primera barra del día actual
    # necesitamos el valor calculado hasta el día ANTERIOR (ya cerrado).
    daily_vol_shifted = daily_vol.shift(1)
    vol_ref_by_day = daily_vol_shifted.reindex(day_keys.values)
    vol_ref = pd.Series(vol_ref_by_day.values, index=df.index)

    sma_trend = close.rolling(n_trend, min_periods=n_trend).mean()

    first_bar_open = open_.where(is_first_bar).groupby(day_keys).transform("first")
    first_bar_low = df["low"].where(is_first_bar).groupby(day_keys).transform("first")
    # Propagamos el valor de la primera barra a toda la sesión del día.
    first_bar_open_of_day = open_.where(is_first_bar).reindex(df.index)
    first_bar_open_of_day = first_bar_open_of_day.groupby(day_keys).transform(
        lambda s: s.ffill()
    )
    first_bar_low_of_day = df["low"].where(is_first_bar).reindex(df.index)
    first_bar_low_of_day = first_bar_low_of_day.groupby(day_keys).transform(
        lambda s: s.ffill()
    )

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar
    out["gap"] = gap
    out["vol_ref"] = vol_ref
    out["sma_trend"] = sma_trend
    out["first_bar_open_of_day"] = first_bar_open_of_day
    out["first_bar_low_of_day"] = first_bar_low_of_day
    out["gap_threshold"] = -z_gap * vol_ref
    out["day_key_code"] = pd.factorize(day_keys.values)[0]
    return out


def generate_signals(df, z_gap, n_vol, n_trend, hold_bars):
    close = df["close"]
    open_ = df["open"]
    ind = indicators(df, z_gap, n_vol, n_trend, hold_bars)

    is_first_bar = ind["is_first_bar"]
    gap = ind["gap"]
    gap_threshold = ind["gap_threshold"]
    sma_trend = ind["sma_trend"]
    first_bar_low_of_day = ind["first_bar_low_of_day"]
    day_key_code = ind["day_key_code"]

    cond_gap = gap <= gap_threshold
    cond_confirm = close > open_
    cond_trend = close >= sma_trend

    entry_candidate = is_first_bar & cond_gap & cond_confirm & cond_trend
    entry_candidate = entry_candidate.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_day = -1

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            stop_hit = close.iloc[i] < first_bar_low_of_day.iloc[i] if not np.isnan(
                first_bar_low_of_day.iloc[i]
            ) else False
            time_exit = bars_held >= hold_bars
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_day = -1
            continue

        if entry_candidate.iloc[i]:
            cur_day = day_key_code.iloc[i]
            if cur_day != entry_day:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_day = cur_day

    return entries, exits