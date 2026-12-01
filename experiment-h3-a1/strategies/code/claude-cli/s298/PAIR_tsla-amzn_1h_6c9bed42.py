import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "g_entrada": (0.5, 3.0, "float"),
    "hold_bars": (1, 5, "int"),
    "take_frac": (0.2, 1.5, "float"),
}


def _sesion_base(df_a, df_b, ventana):
    """Construye, de forma causal, el retorno de apertura de cada pata,
    el gap relativo del dia y su normalizacion por la volatilidad
    historica del propio gap (excluyendo el dia en curso)."""
    idx = df_a.index
    day_key = idx.normalize()

    bar_num = df_a.groupby(day_key).cumcount()
    day_size = df_a.groupby(day_key)["close"].transform("size")

    # "first" de cada dia solo depende de la barra 0 de ese dia, que ya
    # ocurrio antes que cualquier barra con bar_num >= 1: no hay fuga.
    first_open_a = df_a.groupby(day_key)["open"].transform("first")
    first_close_a = df_a.groupby(day_key)["close"].transform("first")
    first_open_b = df_b.groupby(day_key)["open"].transform("first")
    first_close_b = df_b.groupby(day_key)["close"].transform("first")

    r_a = np.log(first_close_a / first_open_a)
    r_b = np.log(first_close_b / first_open_b)
    gap_rel = r_a - r_b

    daily_gap = gap_rel.groupby(day_key).first()
    min_p = max(10, ventana // 2)
    daily_std = daily_gap.rolling(ventana, min_periods=min_p).std()
    daily_std_causal = daily_std.shift(1)  # nunca usa la dispersion del dia actual

    day_series = pd.Series(day_key, index=idx)
    gap_std = day_series.map(daily_std_causal)

    g = gap_rel / gap_std

    return pd.DataFrame(
        {
            "day_key": day_key,
            "bar_num": bar_num,
            "day_size": day_size,
            "r_a": r_a,
            "r_b": r_b,
            "gap_rel": gap_rel,
            "gap_std": gap_std,
            "g": g,
        },
        index=idx,
    )


def indicators(df_a, df_b, ventana, g_entrada, hold_bars, take_frac):
    base = _sesion_base(df_a, df_b, ventana)
    return base[["r_a", "r_b", "gap_rel", "gap_std", "g", "bar_num"]].copy()


def generate_signals(df_a, df_b, ventana, g_entrada, hold_bars, take_frac):
    base = _sesion_base(df_a, df_b, ventana)
    idx = df_a.index
    n = len(idx)

    day_key = base["day_key"].values
    bar_num = base["bar_num"].values
    is_last_bar = base["bar_num"].values == (base["day_size"].values - 1)
    gap_rel = base["gap_rel"].values
    g = base["g"].values

    open_a = df_a["open"].values
    close_a = df_a["close"].values
    open_b = df_b["open"].values
    close_b = df_b["close"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = None
    entry_i = -1
    entry_open_a = np.nan
    entry_open_b = np.nan
    entry_gap_abs = np.nan
    entry_day = None

    for i in range(n):
        if posicion is not None:
            bars_held = i - entry_i
            ret_a = math.log(close_a[i] / entry_open_a)
            ret_b = math.log(close_b[i] / entry_open_b)
            sign = 1.0 if posicion == "largo" else -1.0
            ret_pnl = sign * (ret_a - ret_b)

            cambio_dia = day_key[i] != entry_day
            salir = (
                bars_held >= hold_bars
                or ret_pnl >= take_frac * entry_gap_abs
                or is_last_bar[i]
                or cambio_dia
            )
            if salir:
                if posicion == "largo":
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = None

        # No se abre posicion nueva en la ultima barra de la sesion:
        # no habria tiempo para mantenerla ni sentido a cerrarla ya mismo.
        if posicion is None and bar_num[i] == 1 and not is_last_bar[i]:
            g_i = g[i]
            if math.isfinite(g_i):
                if g_i <= -g_entrada:
                    entradas_largo[i] = True
                    posicion = "largo"
                    entry_i = i
                    entry_open_a = open_a[i]
                    entry_open_b = open_b[i]
                    entry_gap_abs = abs(gap_rel[i])
                    entry_day = day_key[i]
                elif g_i >= g_entrada:
                    entradas_corto[i] = True
                    posicion = "corto"
                    entry_i = i
                    entry_open_a = open_a[i]
                    entry_open_b = open_b[i]
                    entry_gap_abs = abs(gap_rel[i])
                    entry_day = day_key[i]

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto