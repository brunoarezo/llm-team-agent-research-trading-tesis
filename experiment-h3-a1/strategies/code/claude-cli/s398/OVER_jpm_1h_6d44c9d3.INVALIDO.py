import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debilidad": (-2.5, 1.5, "float"),
    "hold_barras": (1, 10, "int"),
    "ventana_rango": (5, 60, "int"),
}


def _session_features(df, ventana_rango):
    """Construye, sin usar información futura, las piezas intermedias
    necesarias para detectar la última barra de cada sesión, el retorno
    de la sesión completada (solo materializado en esa última barra) y
    el z-score de ese retorno contra la dispersión típica de los
    `ventana_rango` días hábiles previos (excluyendo el día actual)."""

    date_key = pd.Series(df.index.normalize(), index=df.index)
    close = df["close"]

    grp = date_key
    # Nº de barra dentro del día (0 = primera barra). Solo depende de las
    # barras ya transcurridas ese mismo día -> no usa información futura.
    bar_in_day = close.groupby(grp).cumcount()

    # El tamaño del grupo solo se usa para marcar, por igualdad, la ÚLTIMA
    # barra del día. Esa igualdad solo resulta verdadera en la barra que,
    # por definición, ya cerró la sesión (todas las barras del día ya
    # ocurrieron en ese instante), así que no hay fuga de información.
    day_size = close.groupby(grp).transform("size")
    last_bar_of_day = bar_in_day == (day_size - 1)

    # Cierre de la primera barra del día: siempre disponible (ya ocurrió).
    first_close_of_day = close.groupby(grp).transform("first")
    # Cierre "final" crudo del día (contaminado de futuro para barras
    # intermedias). Lo neutralizamos de inmediato dejándolo NaN salvo en
    # la propia última barra, donde coincide con el cierre ya observado
    # de esa misma barra (sin fuga).
    last_close_raw = close.groupby(grp).transform("last")

    session_return = pd.Series(np.nan, index=df.index)
    session_return[last_bar_of_day] = (
        last_close_raw[last_bar_of_day] / first_close_of_day[last_bar_of_day] - 1.0
    )

    # Serie diaria (una observación por día, solo en la barra de cierre).
    daily_return = session_return.groupby(grp).max()

    min_p = max(3, ventana_rango // 2)
    # shift(1) positivo -> usa solo la ventana de días HÁBILES ANTERIORES,
    # excluyendo el propio día que se está evaluando.
    daily_std = daily_return.rolling(ventana_rango, min_periods=min_p).std().shift(1)

    daily_std_mapped = date_key.map(daily_std)
    z = session_return / daily_std_mapped

    return bar_in_day, last_bar_of_day, session_return, daily_std_mapped, z, date_key


def indicators(df, umbral_debilidad, hold_barras, ventana_rango):
    bar_in_day, last_bar_of_day, session_return, daily_std_mapped, z, _ = _session_features(
        df, ventana_rango
    )

    out = pd.DataFrame(index=df.index)
    out["bar_in_day"] = bar_in_day.astype(float)
    out["last_bar_of_day"] = last_bar_of_day.astype(int)
    out["session_return"] = session_return
    out["daily_std_ventana"] = daily_std_mapped
    out["z_score"] = z
    out["umbral_debilidad"] = float(umbral_debilidad)
    out["hold_barras"] = float(hold_barras)
    return out


def generate_signals(df, umbral_debilidad, hold_barras, ventana_rango):
    bar_in_day, last_bar_of_day, session_return, daily_std_mapped, z, date_key = _session_features(
        df, ventana_rango
    )

    entries = last_bar_of_day & z.notna() & (z < umbral_debilidad)
    entries = entries.fillna(False)

    # Marca la primera barra del día siguiente a cada día con entrada.
    start_marker = entries.shift(1).fillna(False).astype(bool)
    # Propaga esa marca a todas las barras de ese día siguiente (usando
    # solo la primera barra del propio día, ya conocida al llegar a
    # cualquier barra posterior del mismo día).
    gate = start_marker.groupby(date_key).transform("max").astype(bool)

    scheduled_exit = bar_in_day == (hold_barras - 1)
    forced_exit = last_bar_of_day

    exits = gate & (scheduled_exit | forced_exit)
    exits = exits.fillna(False)

    return entries, exits