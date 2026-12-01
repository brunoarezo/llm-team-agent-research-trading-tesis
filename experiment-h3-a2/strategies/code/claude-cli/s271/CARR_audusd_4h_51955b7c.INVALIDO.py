import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_caida": (0.5, 3.0, "float"),
    "vol_n": (8, 52, "int"),
    "hold_bars": (1, 12, "int"),
    "max_bars": (5, 40, "int"),
}


def _compute(df, umbral_caida, vol_n, hold_bars, max_bars):
    idx = df.index
    close = df["close"]

    weekday = pd.Series(idx.dayofweek, index=idx)
    iso = idx.isocalendar()
    week_key = (
        pd.Series(iso["year"].values, index=idx).astype(str)
        + "_"
        + pd.Series(iso["week"].values, index=idx).astype(str)
    )

    # última barra de cada viernes: se identifica por el horario de calendario
    # (dato conocido de antemano, no por precios futuros)
    is_friday = weekday == 4
    ts_int = pd.Series(idx.asi8, index=idx)
    friday_ts = ts_int.where(is_friday)
    last_friday_ts = friday_ts.groupby(week_key).transform("max")
    is_last_friday_bar = (is_friday & (ts_int == last_friday_ts)).fillna(False)

    # la barra siguiente a la última de cada viernes = reapertura de la semana
    is_new_week_start = is_last_friday_bar.shift(1, fill_value=False)

    friday_close = close.where(is_last_friday_bar).ffill()
    weekly_return_all = friday_close.pct_change()
    weekly_return = weekly_return_all.where(is_last_friday_bar)

    fri_ret_compact = weekly_return.dropna()
    vol_n_i = int(vol_n)
    min_p = max(2, vol_n_i // 2)
    vol_compact = fri_ret_compact.rolling(vol_n_i, min_periods=min_p).std()
    # solo se usa la dispersión de semanas ESTRICTAMENTE anteriores
    vol_compact_prior = vol_compact.shift(1)
    weekly_vol = vol_compact_prior.reindex(idx).ffill()

    normalized_return = weekly_return / weekly_vol.replace(0.0, np.nan)

    week_id = is_new_week_start.cumsum()
    bars_since_reopen = df.groupby(week_id).cumcount().astype(float)
    bars_since_reopen = bars_since_reopen.where(week_id > 0, np.nan)

    # entra si la semana NO fue de liquidación severa (retorno normalizado
    # por encima de -umbral_caida desviaciones)
    entries = (
        is_last_friday_bar
        & normalized_return.notna()
        & (normalized_return > -float(umbral_caida))
    )

    hold_bars_i = int(hold_bars)
    max_bars_i = int(max_bars)

    # salida principal: hold_bars barras después de la reapertura semanal
    exits_time = (week_id > 0) & (bars_since_reopen == (hold_bars_i - 1))

    entry_id = entries.cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount().astype(float)
    bars_since_entry = bars_since_entry.where(entry_id > 0, np.nan)
    # salida de seguridad por tiempo máximo desde la entrada
    exits_maxbars = (entry_id > 0) & (bars_since_entry >= max_bars_i)

    exits = (exits_time | exits_maxbars).fillna(False)
    entries = entries.fillna(False)

    return {
        "is_last_friday_bar": is_last_friday_bar,
        "is_new_week_start": is_new_week_start,
        "weekly_return": weekly_return,
        "weekly_vol": weekly_vol,
        "normalized_return": normalized_return,
        "bars_since_reopen": bars_since_reopen,
        "bars_since_entry": bars_since_entry,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, umbral_caida, vol_n, hold_bars, max_bars):
    c = _compute(df, umbral_caida, vol_n, hold_bars, max_bars)
    out = pd.DataFrame(index=df.index)
    out["weekly_return"] = c["weekly_return"]
    out["weekly_vol"] = c["weekly_vol"]
    out["normalized_return"] = c["normalized_return"]
    out["is_last_friday_bar"] = c["is_last_friday_bar"].astype(float)
    out["is_new_week_start"] = c["is_new_week_start"].astype(float)
    out["bars_since_reopen"] = c["bars_since_reopen"]
    out["bars_since_entry"] = c["bars_since_entry"]
    return out


def generate_signals(df, umbral_caida, vol_n, hold_bars, max_bars):
    c = _compute(df, umbral_caida, vol_n, hold_bars, max_bars)
    return c["entries"], c["exits"]