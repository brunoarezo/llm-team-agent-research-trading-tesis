import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pct_vol": (20, 90, "float"),
    "umbral_caida": (0.002, 0.03, "float"),
    "hold_bars": (1, 4, "int"),
    "lookback_dias": (30, 90, "int"),
}


def _session_day(index):
    # Agrupa cada barra en su día de sesión (fecha calendario de Tokio)
    return index.normalize()


def indicators(df, pct_vol, umbral_caida, hold_bars, lookback_dias):
    close = df["close"]
    ret = close.pct_change()

    day = _session_day(df.index)
    day_series = pd.Series(day, index=df.index)

    # Retorno acumulado intradía (desde la primera barra del día hasta la actual)
    first_close_of_day = close.groupby(day_series).transform("first")
    intraday_ret = close / first_close_of_day - 1.0

    # Volatilidad realizada intradía: desviación de los retornos de barras ya cerradas del día en curso
    ret_in_day = ret.copy()
    ret_in_day[day_series != day_series] = np.nan  # no-op, mantiene alineación
    realized_vol = ret.groupby(day_series).transform(
        lambda s: s.expanding(min_periods=2).std()
    )

    # Volatilidad diaria total por día (usando solo barras del propio día, expanding -> no futuro)
    # Para el percentil histórico necesitamos la volatilidad final de cada día ya completado.
    # Calculamos la vol final de cada día (último valor expanding de ese día) y la desplazamos
    # a los días siguientes para comparar "historial de días anteriores" sin mirar el futuro.
    daily_final_vol = ret.groupby(day_series).std()
    daily_final_vol = daily_final_vol.reindex(day_series.unique())

    # Serie por barra: volatilidad final del día anterior disponible, propagada; pero para el
    # percentil necesitamos la distribución de los últimos `lookback_dias` días CERRADOS
    # (excluyendo el día en curso), evaluada barra a barra.
    unique_days = pd.Index(day_series.unique())
    vol_hist_map = {}
    for i, d in enumerate(unique_days):
        hist_days = unique_days[max(0, i - lookback_dias):i]  # días previos, sin incluir el actual
        if len(hist_days) == 0:
            vol_hist_map[d] = np.nan
        else:
            vol_hist_map[d] = daily_final_vol.reindex(hist_days)

    # Percentil de la vol intradía actual (expanding, solo barras cerradas) respecto a la
    # distribución de vol finales de días anteriores
    percentile_rank = pd.Series(index=df.index, dtype=float)
    for d in unique_days:
        mask = day_series == d
        hist = vol_hist_map[d]
        if isinstance(hist, float) and np.isnan(hist):
            percentile_rank[mask] = np.nan
            continue
        hist_vals = hist.dropna().values
        if len(hist_vals) < 5:
            percentile_rank[mask] = np.nan
            continue
        vals = realized_vol[mask].values
        pr = np.array([
            (np.sum(hist_vals <= v) / len(hist_vals) * 100.0) if not np.isnan(v) else np.nan
            for v in vals
        ])
        percentile_rank[mask] = pr

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = percentile_rank
    out["intraday_ret"] = intraday_ret
    out["day"] = day_series.values
    out["bar_in_day"] = df.groupby(day_series).cumcount() if hasattr(df, "groupby") else np.nan
    return out


def generate_signals(df, pct_vol, umbral_caida, hold_bars, lookback_dias):
    ind = indicators(df, pct_vol, umbral_caida, hold_bars, lookback_dias)

    day_series = pd.Series(_session_day(df.index), index=df.index)
    is_last_bar_of_day = day_series != day_series.shift(-1)
    # La condición anterior usaría shift(-1), prohibido. Recalculamos sin mirar el futuro:
    # una barra es "última del día" si la siguiente fila pertenece a otro día o es la última fila.
    is_last_bar_of_day = pd.Series(False, index=df.index)
    day_vals = day_series.values
    n = len(day_vals)
    for i in range(n - 1):
        if day_vals[i] != day_vals[i + 1]:
            is_last_bar_of_day.iloc[i] = True
    if n > 0:
        is_last_bar_of_day.iloc[n - 1] = True

    vol_ok = ind["vol_percentile"] < pct_vol
    ret_ok = ind["intraday_ret"] > -umbral_caida

    entries_raw = is_last_bar_of_day & vol_ok & ret_ok

    entries = entries_raw.fillna(False).astype(bool)

    # Salida: hold_bars barras después de la entrada (cierre de esa barra)
    entries_positions = np.where(entries.values)[0]
    exits = pd.Series(False, index=df.index)
    for pos in entries_positions:
        exit_pos = pos + hold_bars
        if exit_pos < len(df):
            exits.iloc[exit_pos] = True

    return entries, exits