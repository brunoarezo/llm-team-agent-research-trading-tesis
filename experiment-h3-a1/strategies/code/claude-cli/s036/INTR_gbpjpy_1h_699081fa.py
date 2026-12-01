import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (9, 14, "int"),      # inicio de la ventana de sesión americana (UTC)
    "hora_fin": (18, 23, "int"),     # fin de la ventana de sesión americana (UTC)
    "umbral": (0.10, 0.45, "float"), # pos_us maximo (extremo bajo del rango) para gatillar entrada
    "mult": (0.8, 2.5, "float"),     # multiplo de la mediana de rango_us exigido a la sesion
    "hold_bars": (3, 20, "int"),     # barras maximas en la operacion
}


def _session_stats(df, hora_ini, hora_fin):
    """Calcula, de forma causal, las estadisticas de la sesion americana:
    rango_us, pos_us, punto medio y minimo de sesion, cada uno con valor
    valido unicamente en la barra en que la sesion cierra (hora == hora_fin).
    Dentro de la sesion se usa maximo/minimo corridos (cummax/cummin), nunca
    el maximo/minimo de toda la sesion aplicado a barras anteriores.
    """
    hours = df.index.hour
    in_session = (hours >= hora_ini) & (hours <= hora_fin)

    session_date = pd.Series(df.index.date, index=df.index)

    sub_high = df.loc[in_session, "high"]
    sub_low = df.loc[in_session, "low"]
    sub_id = session_date.loc[in_session]

    run_high_sub = sub_high.groupby(sub_id).cummax()
    run_low_sub = sub_low.groupby(sub_id).cummin()

    run_high = run_high_sub.reindex(df.index)
    run_low = run_low_sub.reindex(df.index)

    is_close = in_session & (hours == hora_fin)

    rango_us_full = run_high - run_low
    pos_us_full = (df["close"] - run_low) / rango_us_full.replace(0, np.nan)
    mid_us_full = (run_high + run_low) / 2.0

    rango_us = rango_us_full.where(is_close)
    pos_us = pos_us_full.where(is_close)
    mid_us = mid_us_full.where(is_close)
    low_us = run_low.where(is_close)

    # mediana de rango_us de las ultimas 20 sesiones (solo sesiones ya
    # cerradas hasta el momento, incluida la actual)
    close_idx = rango_us.dropna().index
    median_at_close = rango_us.loc[close_idx].rolling(20, min_periods=5).median()
    median_rango = pd.Series(np.nan, index=df.index)
    median_rango.loc[close_idx] = median_at_close

    return rango_us, pos_us, mid_us, low_us, median_rango, is_close


def indicators(df, hora_ini, hora_fin, umbral, mult, hold_bars):
    rango_us, pos_us, mid_us, low_us, median_rango, is_close = _session_stats(
        df, hora_ini, hora_fin
    )

    out = pd.DataFrame(index=df.index)
    out["rango_us"] = rango_us.ffill()
    out["pos_us"] = pos_us.ffill()
    out["median_rango_20"] = median_rango.ffill()
    out["session_mid"] = mid_us.ffill()
    out["session_low"] = low_us.ffill()
    out["extension_ratio"] = out["rango_us"] / (mult * out["median_rango_20"])
    return out


def generate_signals(df, hora_ini, hora_fin, umbral, mult, hold_bars):
    rango_us, pos_us, mid_us, low_us, median_rango, is_close = _session_stats(
        df, hora_ini, hora_fin
    )

    cond = (pos_us <= umbral) & (rango_us >= mult * median_rango)
    cond = cond.fillna(False)

    # la senal se conoce al cerrar la barra de hora_fin; se opera en la
    # primera barra siguiente (apertura asiatica)
    entries = cond.shift(1).fillna(False).astype(bool)

    mid_entry = mid_us.shift(1)
    low_entry = low_us.shift(1)

    session_mid_active = mid_entry.where(entries).ffill()
    session_low_active = low_entry.where(entries).ffill()

    grp_id = entries.cumsum()
    bars_since_entry = df.groupby(grp_id).cumcount()

    exit_hold = (bars_since_entry >= hold_bars) & (grp_id > 0)
    exit_mid = (df["close"] >= session_mid_active).fillna(False)
    exit_invalid = (df["low"] < session_low_active).fillna(False)

    exits = (exit_hold | exit_mid | exit_invalid).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits