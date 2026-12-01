import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_sesion": (4, 9, "int"),       # barras de 1h esperadas en una sesion regular completa
    "vent_rango": (10, 60, "int"),        # sesiones previas para la mediana del rango relativo
    "rango_max_mult": (0.5, 2.0, "float"),# multiplicador del rango mediano admitido
    "vent_tend": (5, 40, "int"),          # sesiones previas para la media movil de cierres
}


def _session_ids(df):
    # Identificador de sesion creciente, basado solo en el orden cronologico
    # de las barras ya vistas (sin usar barras futuras).
    days = pd.Series(df.index.date, index=df.index)
    codes, _ = pd.factorize(days, sort=False)
    return pd.Series(codes, index=df.index)


def _session_level_values(session_id, is_last_bar, rango_rel, close):
    # Una fila por sesion (la de su ultima barra), en orden cronologico.
    tmp = pd.DataFrame(
        {
            "session_id": session_id.values,
            "rango": rango_rel.values,
            "close": close.values,
            "is_last": is_last_bar.values,
        },
        index=session_id.index,
    )
    ends = tmp[tmp["is_last"]].drop_duplicates("session_id", keep="first")
    ends = ends.set_index("session_id").sort_index()
    return ends


def _compute_core(df, barras_sesion, vent_rango, vent_tend):
    session_id = _session_ids(df)

    # Posicion de la barra dentro de su sesion: 0,1,2,... usando solo el
    # orden de las barras ya observadas (groupby.cumcount es causal).
    bar_in_session = session_id.groupby(session_id).cumcount()

    is_last_bar = bar_in_session == (barras_sesion - 1)
    is_first_bar = bar_in_session == 0

    # Maximo/minimo acumulado DENTRO de la sesion: en cada barra solo usa
    # las barras de esa sesion ya vistas hasta el momento (causal).
    session_high_so_far = df.groupby(session_id)["high"].cummax()
    session_low_so_far = df.groupby(session_id)["low"].cummin()
    rango_sesion_rel = (session_high_so_far - session_low_so_far) / df["close"]

    # Valores "de cierre de sesion" (uno por sesion, en su ultima barra).
    ends = _session_level_values(session_id, is_last_bar, rango_sesion_rel, df["close"])

    # Mediana del rango relativo de las `vent_rango` sesiones ANTERIORES
    # (shift(1) sobre la serie por-sesion excluye la sesion actual: causal).
    mediana_prev_por_sesion = (
        ends["rango"].rolling(vent_rango, min_periods=vent_rango).median().shift(1)
    )

    # Media movil de los cierres de sesion de las `vent_tend` sesiones hasta
    # la actual inclusive (en la ultima barra de la sesion su cierre ya es
    # dato observado: no hay informacion futura).
    media_tend_por_sesion = ends["close"].rolling(vent_tend, min_periods=vent_tend).mean()

    mediana_rango_sesiones_prev = pd.Series(np.nan, index=df.index)
    media_tend_cierres = pd.Series(np.nan, index=df.index)

    mask = is_last_bar
    sid_at_mask = session_id[mask]
    mediana_rango_sesiones_prev[mask] = sid_at_mask.map(mediana_prev_por_sesion)
    media_tend_cierres[mask] = sid_at_mask.map(media_tend_por_sesion)

    return {
        "session_id": session_id,
        "bar_in_session": bar_in_session,
        "is_last_bar": is_last_bar,
        "is_first_bar": is_first_bar,
        "rango_sesion_rel": rango_sesion_rel,
        "mediana_rango_sesiones_prev": mediana_rango_sesiones_prev,
        "media_tend_cierres": media_tend_cierres,
    }


def indicators(df, barras_sesion, vent_rango, rango_max_mult, vent_tend):
    core = _compute_core(df, barras_sesion, vent_rango, vent_tend)

    umbral_rango = rango_max_mult * core["mediana_rango_sesiones_prev"]

    out = pd.DataFrame(index=df.index)
    out["rango_sesion_rel"] = core["rango_sesion_rel"]
    out["mediana_rango_sesiones_prev"] = core["mediana_rango_sesiones_prev"]
    out["umbral_rango"] = umbral_rango
    out["media_tend_cierres"] = core["media_tend_cierres"]
    out["is_last_bar"] = core["is_last_bar"].astype(float)
    out["is_first_bar"] = core["is_first_bar"].astype(float)
    return out


def generate_signals(df, barras_sesion, vent_rango, rango_max_mult, vent_tend):
    core = _compute_core(df, barras_sesion, vent_rango, vent_tend)

    is_last_bar = core["is_last_bar"]
    is_first_bar = core["is_first_bar"]
    rango_sesion_rel = core["rango_sesion_rel"]
    mediana_prev = core["mediana_rango_sesiones_prev"]
    media_tend = core["media_tend_cierres"]

    umbral_rango = rango_max_mult * mediana_prev

    cond_rango = mediana_prev.notna() & (rango_sesion_rel < umbral_rango)
    cond_tend = media_tend.notna() & (df["close"] > media_tend)

    entries = (is_last_bar & cond_rango & cond_tend).fillna(False).astype(bool)

    # Salida al cierre de la primera barra de la sesion siguiente.
    exits = is_first_bar.fillna(False).astype(bool)

    # Salida forzada si la entrada cae en la ultima barra disponible de toda
    # la serie (no existe barra siguiente donde salir).
    if len(df) > 0 and bool(entries.iloc[-1]):
        exits.iloc[-1] = True

    entries.name = None
    exits.name = None
    return entries, exits