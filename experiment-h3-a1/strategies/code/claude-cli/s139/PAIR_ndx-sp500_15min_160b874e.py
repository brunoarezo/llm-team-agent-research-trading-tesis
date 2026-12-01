import pandas as pd
import numpy as np

PARAM_SPACE = {
    "apertura_min": (510, 630, "int"),   # minuto del día (desde medianoche) de inicio de ventana; centrado en 570 = 9:30
    "duracion_min": (15, 90, "int"),     # duración en minutos de la ventana de entrada tras la apertura
    "ref_n": (5, 60, "int"),             # nº de barras de 15min de la sesión previa usadas para la referencia
    "d_entry": (0.0010, 0.0100, "float"),  # umbral de entrada sobre el log-spread
    "d_exit": (0.0002, 0.0009, "float"),   # umbral de salida por convergencia (siempre < d_entry por diseño de rangos)
}

_BAR_MIN = 15  # timeframe fijo de la estrategia (15min), no es parámetro libre


def _minute_of_day(idx):
    return idx.hour * 60 + idx.minute


def _compute_core(df_a, df_b, ref_n, apertura_min, duracion_min):
    idx = df_a.index

    # log-spread entre los dos índices (solo precios de la barra actual, ya cerrada)
    s = np.log(df_a["close"] / df_b["close"])

    # día de sesión al que pertenece cada barra
    day_key = idx.normalize()

    # media de s por día, usando SOLO las últimas ref_n barras de ESE mismo día
    # (todas anteriores o iguales al cierre de ese día -> nunca futuro respecto a
    # las barras de ese mismo día, y solo se usará para el día SIGUIENTE)
    by_day = pd.Series(s.values, index=day_key)
    day_mean = by_day.groupby(level=0).apply(lambda x: x.tail(ref_n).mean())
    day_mean = day_mean.sort_index()

    # la referencia de un día es la de la sesión previa (shift de 1 día en el
    # índice de días), es decir datos ya cerrados antes de que empiece la ventana
    ref_by_day = day_mean.shift(1)
    ref_map = ref_by_day.to_dict()
    ref = pd.Series(day_key.map(ref_map), index=idx, dtype=float)

    diff = s - ref

    minute_of_day = pd.Series(_minute_of_day(idx), index=idx)

    # la ventana y el "último tramo" de la ventana dependen únicamente del
    # minuto de la propia barra actual y de los parámetros (fijos, conocidos
    # de antemano) -> no se usa ninguna barra futura ni estadístico global
    ventana_fin = apertura_min + duracion_min
    is_window = (minute_of_day >= apertura_min) & (minute_of_day < ventana_fin)
    is_last_window_bar = is_window & (minute_of_day + _BAR_MIN >= ventana_fin)

    out = pd.DataFrame(
        {
            "s": s,
            "ref": ref,
            "diff": diff,
            "minute_of_day": minute_of_day,
            "is_window": is_window,
            "is_last_window_bar": is_last_window_bar,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_z):
    raise NotImplementedError  # placeholder never used; ver firma real abajo


# --- firma real requerida por el contrato ---

def indicators(df_a, df_b, apertura_min, duracion_min, ref_n, d_entry, d_exit):
    core = _compute_core(df_a, df_b, ref_n, apertura_min, duracion_min)
    core["d_entry"] = d_entry
    core["d_exit"] = d_exit
    return core


def generate_signals(df_a, df_b, apertura_min, duracion_min, ref_n, d_entry, d_exit):
    core = _compute_core(df_a, df_b, ref_n, apertura_min, duracion_min)

    diff = core["diff"]
    is_window = core["is_window"]
    is_last_window_bar = core["is_last_window_bar"]
    valid = diff.notna()

    # entradas solo dentro de la ventana, con referencia ya disponible, y
    # nunca en la última barra de la ventana (no tiene sentido abrir y forzar
    # el cierre en la misma barra)
    puede_entrar = is_window & (~is_last_window_bar) & valid

    entradas_largo = puede_entrar & (diff < -d_entry)
    entradas_corto = puede_entrar & (diff > d_entry)

    # salida por convergencia dentro de la ventana, o cierre forzado en la
    # última barra de la ventana (lo que ocurra primero)
    salida = (is_window & valid & (diff.abs() < d_exit)) | is_last_window_bar
    salida = salida.fillna(False)

    salidas_largo = salida.copy()
    salidas_corto = salida.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto