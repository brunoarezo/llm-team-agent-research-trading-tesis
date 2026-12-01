import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (0, 23, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "n_sesiones": (10, 40, "int"),
    "hold_bars": (1, 12, "int"),
}


def indicators(df, hora_cierre, vol_mult, n_sesiones, hold_bars):
    # Distancia ciclica (en horas, 0-24) entre la hora de cada barra y la
    # hora objetivo de cierre de sesion. Con una rejilla de 2h, la barra mas
    # cercana a cualquier hora entera queda siempre a <=1h de distancia, asi
    # que este filtro identifica de forma robusta el tramo de cierre sin
    # depender de la fase exacta con la que vienen alineadas las barras.
    hours = df.index.hour.astype(float)
    raw_diff = np.abs(hours - hora_cierre) % 24
    cyclic_dist = np.minimum(raw_diff, 24 - raw_diff)
    is_close_hour = (cyclic_dist <= 1.0).astype(int)

    # Volumen medio de tics para esa misma hora del dia, calculado solo con
    # las n_sesiones ocurrencias PASADAS de esa hora (shift(1) excluye la
    # barra actual antes de promediar).
    hour_key = pd.Series(df.index.hour, index=df.index)
    volume = df["volume"].astype(float)
    min_periods = max(2, n_sesiones // 4)
    avg_hour_volume = volume.groupby(hour_key).transform(
        lambda s: s.shift(1).rolling(n_sesiones, min_periods=min_periods).mean()
    )

    vol_ratio = volume / avg_hour_volume

    out = pd.DataFrame(index=df.index)
    out["cyclic_dist_hora_cierre"] = cyclic_dist
    out["is_close_hour"] = is_close_hour
    out["avg_hour_volume"] = avg_hour_volume
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, hora_cierre, vol_mult, n_sesiones, hold_bars):
    ind = indicators(df, hora_cierre, vol_mult, n_sesiones, hold_bars)

    close_hour = ind["is_close_hour"] == 1
    activity_ok = ind["vol_ratio"] > vol_mult

    entries = (close_hour & activity_ok).fillna(False).astype(bool)

    # Salida puramente temporal: hold_bars barras despues de cada entrada
    # (el tramo de reapertura de la sesion siguiente). Un shift positivo
    # solo usa entradas ya conocidas del pasado, sin mirar al futuro.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits