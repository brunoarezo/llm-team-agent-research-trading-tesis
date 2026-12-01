import pandas as pd

PARAM_SPACE = {
    "barras_antes_cierre": (1, 8, "int"),
    "r_min": (0.0005, 0.01, "float"),
    "vol_k": (0.8, 2.5, "float"),
    "n_dias": (5, 40, "int"),
}


def _session_features(df):
    day = df.index.normalize()
    grp = df.groupby(day)
    n_bars = grp["close"].transform("size")
    bar_idx_from_start = grp.cumcount()
    bar_idx_from_end = n_bars - 1 - bar_idx_from_start
    open_dia = grp["open"].transform("first")
    ret_acum = df["close"] / open_dia - 1.0
    return day, bar_idx_from_end, ret_acum


def indicators(df, barras_antes_cierre, r_min, vol_k, n_dias):
    day, bar_idx_from_end, ret_acum = _session_features(df)
    hora = df.index.time
    vol_media_hora = df.groupby(hora)["volume"].transform(
        lambda s: s.shift(1).rolling(n_dias, min_periods=max(2, n_dias // 2)).mean()
    )
    ratio_volumen = df["volume"] / vol_media_hora
    es_barra_señal = (bar_idx_from_end == barras_antes_cierre)

    out = pd.DataFrame(index=df.index)
    out["ret_acum_sesion"] = ret_acum
    out["ratio_volumen"] = ratio_volumen
    out["bar_idx_from_end"] = bar_idx_from_end.astype(float)
    out["es_barra_señal"] = es_barra_señal.astype(float)
    out["condicion_bruta"] = ((ret_acum > r_min) & (ratio_volumen > vol_k)).astype(float)
    return out


def generate_signals(df, barras_antes_cierre, r_min, vol_k, n_dias):
    day, bar_idx_from_end, ret_acum = _session_features(df)
    hora = df.index.time
    vol_media_hora = df.groupby(hora)["volume"].transform(
        lambda s: s.shift(1).rolling(n_dias, min_periods=max(2, n_dias // 2)).mean()
    )
    ratio_volumen = df["volume"] / vol_media_hora

    es_barra_señal = (bar_idx_from_end == barras_antes_cierre)
    condicion = (ret_acum > r_min) & (ratio_volumen > vol_k) & es_barra_señal
    condicion = condicion.fillna(False)

    entries = condicion.shift(1).fillna(False)

    low_señal = df["low"].where(es_barra_señal)
    low_señal = low_señal.groupby(day).ffill()

    hubo_entrada_dia = entries.groupby(day).cummax()

    salida_stop = (df["close"] < low_señal) & hubo_entrada_dia
    salida_cierre = (bar_idx_from_end == 0)

    exits = (salida_stop | salida_cierre) & hubo_entrada_dia
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)
    return entries, exits