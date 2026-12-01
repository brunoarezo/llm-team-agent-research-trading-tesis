import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (8, 11, "int"),
    "umbral_ret": (0.1, 1.5, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "rango_n": (5, 30, "int"),
    "hold_bars": (2, 10, "int"),
}


def _session_ids(df):
    # Identificador de sesión (día calendario) para cada barra
    return df.index.normalize()


def indicators(df, hora_entrada, umbral_ret, rango_mult, rango_n, hold_bars):
    idx = df.index
    session = _session_ids(df)

    # Máximo y mínimo intradía por sesión, calculado solo con barras ya vistas (acumulado dentro de la sesión)
    grp = pd.Series(df["high"].values, index=idx).groupby(session)
    high_cum = grp.cummax()
    grp_low = pd.Series(df["low"].values, index=idx).groupby(session)
    low_cum = grp_low.cummin()

    # Apertura y cierre de cada sesión (primer open y último close observados hasta el momento)
    open_series = pd.Series(df["open"].values, index=idx)
    close_series = pd.Series(df["close"].values, index=idx)

    session_open = open_series.groupby(session).transform("first")
    # Cierre final de sesión: se calcula por sesión completa una vez terminada; para no usar futuro,
    # se construye una tabla resumen por sesión con datos ya cerrados (shift a nivel de sesión).
    session_close_final = close_series.groupby(session).transform("last")
    session_high_final = pd.Series(df["high"].values, index=idx).groupby(session).transform("max")
    session_low_final = pd.Series(df["low"].values, index=idx).groupby(session).transform("min")
    session_open_final = session_open

    # Resumen único por sesión (una fila por día) para poder desplazarlo sin fuga de información
    daily = pd.DataFrame({
        "session_open": session_open_final,
        "session_close": session_close_final,
        "session_high": session_high_final,
        "session_low": session_low_final,
    }, index=idx)
    daily["session_id"] = session
    daily_unique = daily.drop_duplicates(subset="session_id").set_index("session_id")

    daily_unique["ret_pct"] = (daily_unique["session_close"] - daily_unique["session_open"]) / daily_unique["session_open"] * 100.0
    daily_unique["rango_pct"] = (daily_unique["session_high"] - daily_unique["session_low"]) / daily_unique["session_open"] * 100.0
    daily_unique["rango_medio"] = daily_unique["rango_pct"].rolling(rango_n, min_periods=rango_n).mean().shift(1)

    # Desplazamos una sesión: los valores de "sesión previa" quedan disponibles solo a partir
    # de que esa sesión ya cerró (uso en el día calendario siguiente).
    prev_ret = daily_unique["ret_pct"].shift(1)
    prev_rango = daily_unique["rango_pct"].shift(1)
    prev_rango_medio = daily_unique["rango_medio"]
    prev_high = daily_unique["session_high"].shift(1)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    map_ret = prev_ret.reindex(session).values
    map_rango = prev_rango.reindex(session).values
    map_rango_medio = prev_rango_medio.reindex(session).values
    map_prev_high = prev_high.reindex(session).values

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.values
    out["hour"] = hour.values
    out["prev_session_ret_pct"] = map_ret
    out["prev_session_rango_pct"] = map_rango
    out["prev_session_rango_medio"] = map_rango_medio
    out["prev_session_high"] = map_prev_high
    out["high_cum"] = high_cum.values
    out["low_cum"] = low_cum.values
    out["close"] = df["close"].values

    return out


def generate_signals(df, hora_entrada, umbral_ret, rango_mult, rango_n, hold_bars):
    ind = indicators(df, hora_entrada, umbral_ret, rango_mult, rango_n, hold_bars)
    idx = df.index
    n = len(df)

    is_wednesday = ind["dow"] == 2
    is_entry_hour = ind["hour"] == hora_entrada

    weak_prev = ind["prev_session_ret_pct"] < -umbral_ret
    calm_prev = ind["prev_session_rango_pct"] <= (rango_mult * ind["prev_session_rango_medio"])

    valid = ind["prev_session_ret_pct"].notna() & ind["prev_session_rango_medio"].notna()

    entries_arr = (is_wednesday & is_entry_hour & weak_prev & calm_prev & valid).values.astype(bool)

    exits_arr = np.zeros(n, dtype=bool)
    close_vals = ind["close"].values
    prev_high_vals = ind["prev_session_high"].values

    entry_positions = np.where(entries_arr)[0]
    for pos in entry_positions:
        target_high = prev_high_vals[pos]
        exit_pos = None
        for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
            if not np.isnan(target_high) and close_vals[j] > target_high:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = min(pos + hold_bars, n - 1)
        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits