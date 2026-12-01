import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_barras": (10, 60, "int"),
    "hold_bars": (1, 3, "int"),
    "hora_cierre": (20, 22, "int"),
    "tick_mult": (0.5, 2.0, "float"),
}


def _session_last_bar_mask(df, hora_cierre):
    horas = df.index.hour
    dias = df.index.normalize()
    es_hora_objetivo = horas == hora_cierre
    serie = pd.Series(es_hora_objetivo, index=df.index)
    grupo = serie.groupby(dias).cumsum()
    max_por_dia = grupo.groupby(dias).transform("max")
    es_ultima_del_dia_objetivo = es_hora_objetivo & (grupo == max_por_dia) & (max_por_dia > 0)
    return es_ultima_del_dia_objetivo


def indicators(df, rango_barras, hold_bars, hora_cierre, tick_mult):
    high_prev = df["high"].shift(1).rolling(rango_barras).max()
    low_prev = df["low"].shift(1).rolling(rango_barras).min()
    rango = (high_prev - low_prev).replace(0, np.nan)

    posicion_en_rango = (df["close"] - low_prev) / rango

    tick_activity = df["volume"]
    mediana_tick_prev = tick_activity.shift(1).rolling(rango_barras).median()
    tick_ratio = tick_activity / mediana_tick_prev

    es_ventana_cierre = _session_last_bar_mask(df, hora_cierre)

    out = pd.DataFrame(index=df.index)
    out["high_prev"] = high_prev
    out["low_prev"] = low_prev
    out["rango"] = rango
    out["posicion_en_rango"] = posicion_en_rango
    out["tick_ratio"] = tick_ratio
    out["es_ventana_cierre"] = es_ventana_cierre.astype(float)
    return out


def generate_signals(df, rango_barras, hold_bars, hora_cierre, tick_mult):
    ind = indicators(df, rango_barras, hold_bars, hora_cierre, tick_mult)

    debilidad = ind["posicion_en_rango"] <= (1.0 / 3.0)
    actividad_alta = ind["tick_ratio"] >= tick_mult
    es_ventana_cierre = ind["es_ventana_cierre"] == 1.0

    condiciones_validas = ind["rango"].notna() & ind["tick_ratio"].notna()

    entries = es_ventana_cierre & debilidad & actividad_alta & condiciones_validas
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high_prev_arr = ind["high_prev"].to_numpy()
    close_arr = df["close"].to_numpy()
    entries_idx = np.where(entries.to_numpy())[0]

    for i in entries_idx:
        objetivo = high_prev_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if not np.isnan(objetivo) and close_arr[j] > objetivo:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite > i:
            exits.iloc[limite] = True

    return entries, exits