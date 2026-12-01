import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.15, 0.5, "float"),
    "rango_max": (1.5, 4.0, "float"),
    "ventana_rango": (10, 30, "int"),
}


def _day_id(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, umbral_cierre, rango_max, ventana_rango):
    day_id = _day_id(df)

    # Máximo y mínimo del día en curso, usando solo información hasta la barra actual (sin lookahead)
    high_dia = df["high"].groupby(day_id).cummax()
    low_dia = df["low"].groupby(day_id).cummin()
    rango_dia_parcial = high_dia - low_dia

    # Posición del cierre dentro del rango del día hasta el momento
    pos_en_rango = (df["close"] - low_dia) / rango_dia_parcial.replace(0, np.nan)

    # Rango final de cada día completo (high-low del día), calculado día a día
    # y luego propagado solo a las barras del día SIGUIENTE mediante shift,
    # para no usar información del día en curso (que aún no cerró) en su propia decisión.
    rango_dia_final = df.groupby(day_id).apply(
        lambda g: pd.Series(g["high"].max() - g["low"].min(), index=g.index)
    )
    rango_dia_final = rango_dia_final.reset_index(level=0, drop=True)

    # Rango del último día completado, alineado a las barras del día siguiente:
    # tomamos, para cada día, el rango final del día anterior (shift a nivel de día).
    rango_por_dia = rango_dia_final.groupby(day_id).first()
    rango_dia_anterior = rango_por_dia.shift(1)
    # media móvil de 'ventana_rango' días de esos rangos ya cerrados (sin incluir el día actual)
    media_rango = rango_dia_anterior.rolling(ventana_rango, min_periods=ventana_rango).mean()

    # Mapeamos esos valores (calculados por día, con solo información pasada) a cada barra
    media_rango_20d = day_id.map(media_rango)
    ratio_rango = rango_dia_parcial / media_rango_20d.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["rango_dia_parcial"] = rango_dia_parcial
    out["media_rango_20d"] = media_rango_20d
    out["ratio_rango"] = ratio_rango
    return out


def generate_signals(df, umbral_cierre, rango_max, ventana_rango):
    ind = indicators(df, umbral_cierre, rango_max, ventana_rango)
    day_id = _day_id(df)

    # última barra de cada día: aquella cuyo día difiere del día de la barra siguiente
    next_day = day_id.shift(-1)
    es_ultima_barra = (next_day != day_id) & next_day.notna()

    condicion_cierre_debil = ind["pos_en_rango"] < umbral_cierre
    condicion_rango_normal = ind["ratio_rango"] < rango_max

    entries = (
        es_ultima_barra
        & condicion_cierre_debil
        & condicion_rango_normal
        & ind["media_rango_20d"].notna()
    ).fillna(False)

    # salida en la primera barra de la sesión siguiente: aquella cuyo día
    # difiere del día de la barra anterior
    prev_day = day_id.shift(1)
    es_primera_barra = (prev_day != day_id) & prev_day.notna()

    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.values)
    if len(entry_idx) > 0:
        first_bar_idx = np.flatnonzero(es_primera_barra.values)
        for ei in entry_idx:
            pos_candidates = first_bar_idx[first_bar_idx > ei]
            if len(pos_candidates) > 0:
                exits.iloc[pos_candidates[0]] = True

    return entries, exits