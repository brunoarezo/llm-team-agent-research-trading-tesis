import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_ret": (2, 10, "int"),               # nº de barras de 1h al cierre del viernes usadas para medir rentabilidad/rango
    "ventana_mediana": (8, 60, "int"),     # nº de semanas pasadas usadas para la mediana de rango del viernes
    "salida_barras": (3, 16, "int"),       # barras máximas en posición tras la apertura de la nueva semana
    "umbral_profit": (0.2, 1.5, "float"),  # múltiplo del rango de referencia para tomar beneficio
    "umbral_stop": (0.2, 2.0, "float"),    # múltiplo del rango de referencia para el stop
}


def _leg_features(leg_df, n_ret, ventana_mediana, is_new_week):
    """Features causales de una pata: rentabilidad y rango de las últimas n_ret
    barras, comparados con la mediana histórica del rango del cierre de semana."""
    close = leg_df["close"]
    high = leg_df["high"]
    low = leg_df["low"]

    ret_n = close.pct_change(n_ret)
    range_pct = (high.rolling(n_ret).max() - low.rolling(n_ret).min()) / close

    # valores tal y como quedaron en la última barra de la semana anterior
    # (la barra inmediatamente previa a la nueva semana, detectada por el hueco horario)
    friday_ret = ret_n.shift(1)
    friday_range = range_pct.shift(1)

    # muestreamos el rango de cierre de semana únicamente en las barras de
    # apertura de semana, y calculamos su mediana usando solo semanas previas
    weekly_sample = friday_range.where(is_new_week)
    weekly_compact = weekly_sample.dropna()
    weekly_median_compact = weekly_compact.shift(1).rolling(
        ventana_mediana, min_periods=max(4, ventana_mediana // 4)
    ).median()
    range_median = weekly_median_compact.reindex(leg_df.index).ffill()

    weak = is_new_week & (friday_ret < 0) & (friday_range < range_median)

    out = pd.DataFrame(index=leg_df.index)
    out["ret_n"] = ret_n
    out["range_pct"] = range_pct
    out["range_median"] = range_median
    out["weak"] = weak.fillna(False)
    return out


def indicators(df_a, df_b, n_ret, ventana_mediana, salida_barras, umbral_profit, umbral_stop):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    # hueco horario entre barras consecutivas: detecta el cierre de fin de
    # semana sin depender de convenciones de calendario/zona horaria
    time_gap_hours = idx.to_series().diff().dt.total_seconds() / 3600.0
    is_new_week = (time_gap_hours > 24.0).fillna(False)

    feat_a = _leg_features(a, n_ret, ventana_mediana, is_new_week)
    feat_b = _leg_features(b, n_ret, ventana_mediana, is_new_week)

    grp = is_new_week.cumsum()
    bars_since_week_start = grp.groupby(grp).cumcount()

    week_open_a = a["close"].where(is_new_week).ffill()
    week_open_b = b["close"].where(is_new_week).ffill()
    cumret_a = a["close"] / week_open_a - 1.0
    cumret_b = b["close"] / week_open_b - 1.0
    spread_ret = cumret_a - cumret_b

    win = max(4, n_ret * 4)
    vol_ref_a = ((a["high"] - a["low"]) / a["close"]).rolling(win).mean()
    vol_ref_b = ((b["high"] - b["low"]) / b["close"]).rolling(win).mean()
    vol_ref = (vol_ref_a + vol_ref_b) / 2.0

    out = pd.DataFrame(index=idx)
    out["is_new_week"] = is_new_week
    out["bars_since_week_start"] = bars_since_week_start
    out["weak_a"] = feat_a["weak"]
    out["weak_b"] = feat_b["weak"]
    out["ret_n_a"] = feat_a["ret_n"]
    out["ret_n_b"] = feat_b["ret_n"]
    out["range_pct_a"] = feat_a["range_pct"]
    out["range_pct_b"] = feat_b["range_pct"]
    out["range_median_a"] = feat_a["range_median"]
    out["range_median_b"] = feat_b["range_median"]
    out["spread_ret"] = spread_ret
    out["vol_ref"] = vol_ref
    return out


def generate_signals(df_a, df_b, n_ret, ventana_mediana, salida_barras, umbral_profit, umbral_stop):
    ind = indicators(df_a, df_b, n_ret, ventana_mediana, salida_barras, umbral_profit, umbral_stop)

    weak_a = ind["weak_a"].fillna(False)
    weak_b = ind["weak_b"].fillna(False)

    # el spread está largo en A (base del cruce que cerró débil) y corto en B
    # cuando solo A mostró el efecto de fin de semana, y al revés cuando
    # solo lo mostró B; si ambos o ninguno lo muestran, no hay señal
    entradas_largo = weak_a & ~weak_b
    entradas_corto = weak_b & ~weak_a

    bars_since = ind["bars_since_week_start"]
    spread_ret = ind["spread_ret"]
    vol_ref = ind["vol_ref"].fillna(0.0)

    tiempo_agotado = bars_since >= salida_barras
    take_profit_largo = spread_ret >= (umbral_profit * vol_ref)
    stop_largo = spread_ret <= -(umbral_stop * vol_ref)
    salidas_largo = tiempo_agotado | take_profit_largo | stop_largo

    take_profit_corto = (-spread_ret) >= (umbral_profit * vol_ref)
    stop_corto = (-spread_ret) <= -(umbral_stop * vol_ref)
    salidas_corto = tiempo_agotado | take_profit_corto | stop_corto

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto