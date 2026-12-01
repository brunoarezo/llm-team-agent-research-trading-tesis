import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_hora": (12, 23, "int"),
    "salida_hora": (0, 12, "int"),
    "k_rango": (0.4, 1.6, "float"),
    "ultimos_dias": (5, 30, "int"),
}


def indicators(df, entrada_hora, salida_hora, k_rango, ultimos_dias):
    idx = df.index
    high = df["high"]
    low = df["low"]

    dow = idx.dayofweek          # Lunes=0 ... Domingo=6
    hour = idx.hour
    day_label = idx.normalize()  # marca del día calendario de cada barra

    # --- rango intradía acumulado (causal) dentro de cada día calendario ---
    day_cummax_high = high.groupby(day_label).cummax()
    day_cummin_low = low.groupby(day_label).cummin()
    intraday_range_so_far = day_cummax_high - day_cummin_low

    # --- rango diario completo por día calendario ---
    daily_high = high.groupby(day_label).max()
    daily_low = low.groupby(day_label).min()
    daily_range = (daily_high - daily_low).sort_index()

    # media móvil del rango diario sobre los "ultimos_dias" días previos
    # completos. El shift(1) desplaza VALORES (no el índice), por lo que
    # excluye siempre el día en curso sin requerir freq en el índice.
    avg_daily_range = daily_range.rolling(ultimos_dias, min_periods=ultimos_dias).mean()
    avg_daily_range_prev = avg_daily_range.shift(1)

    avg_range_prev_per_bar = pd.Series(
        day_label.map(avg_daily_range_prev).values, index=idx
    )

    range_ratio = intraday_range_so_far / avg_range_prev_per_bar

    out = pd.DataFrame(
        {
            "dow": dow,
            "hour": hour,
            "intraday_range_so_far": intraday_range_so_far,
            "avg_daily_range_prev": avg_range_prev_per_bar,
            "range_ratio": range_ratio,
        },
        index=idx,
    )
    return out


def generate_signals(df, entrada_hora, salida_hora, k_rango, ultimos_dias):
    idx = df.index
    ind = indicators(df, entrada_hora, salida_hora, k_rango, ultimos_dias)

    dow = idx.dayofweek
    hour = idx.hour

    # --- ENTRADAS: viernes, hora de entrada, sesión sin pánico ---
    es_viernes_hora = (dow == 4) & (hour == entrada_hora)
    tiene_historico = ind["avg_daily_range_prev"].notna()
    no_panico = ind["intraday_range_so_far"] < (k_rango * ind["avg_daily_range_prev"])

    entries = pd.Series(es_viernes_hora & tiene_historico & no_panico, index=idx).fillna(False)

    # --- SALIDAS: lunes siguiente a la hora de salida; si esa semana no
    # tiene ninguna barra de lunes (festivo), se cierra en la primera barra
    # disponible tras el fin de semana ---
    week_start = (idx - pd.to_timedelta(dow, unit="D")).normalize()

    es_lunes = dow == 0
    es_lunes_hora_salida = es_lunes & (hour == salida_hora)

    es_lunes_serie = pd.Series(es_lunes, index=idx)
    hay_lunes_en_semana = es_lunes_serie.groupby(week_start).transform("any")

    orden_en_semana = es_lunes_serie.groupby(week_start).cumcount()
    es_primera_barra_semana = (orden_en_semana == 0).to_numpy()

    salida_fallback = (~hay_lunes_en_semana.to_numpy()) & es_primera_barra_semana

    exits = pd.Series(es_lunes_hora_salida | salida_fallback, index=idx).fillna(False)

    return entries, exits