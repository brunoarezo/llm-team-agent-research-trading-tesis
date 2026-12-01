import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (10, 60, "int"),        # ventana del z-score del spread
    "vol_win": (10, 60, "int"),      # ventana de volatilidad realizada del spread
    "z_entry": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones estándar
    "z_exit": (0.1, 1.5, "float"),   # umbral de salida (reversión hacia cero)
    "hold_max": (5, 60, "int"),      # barras máximas en posición
}


def indicators(df_a, df_b, z_win, vol_win, z_entry, z_exit, hold_max):
    """
    df_a = usdjpy, df_b = eurjpy.
    Construye el log-spread s = log(usdjpy) - log(eurjpy), su z-score sobre
    z_win barras cerradas y su volatilidad realizada (sobre vol_win barras)
    junto con la mediana expandida (causal) de esa volatilidad.
    """
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(a) - np.log(b)

    spread_mean = spread.rolling(z_win, min_periods=z_win).mean()
    spread_std = spread.rolling(z_win, min_periods=z_win).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    # Volatilidad realizada del spread (variación barra a barra) y su
    # mediana calculada solo con información pasada (expanding, sin mirar
    # al futuro).
    vol_realized = spread.diff().rolling(vol_win, min_periods=vol_win).std(ddof=0)
    vol_median = vol_realized.expanding(min_periods=vol_win).median()

    out = pd.DataFrame(
        {
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_realized": vol_realized,
            "vol_median": vol_median,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, vol_win, z_entry, z_exit, hold_max):
    """
    Largo spread (comprar usdjpy / vender eurjpy) cuando z <= -z_entry con
    volatilidad del spread por encima de su mediana.
    Corto spread (vender usdjpy / comprar eurjpy) cuando z >= +z_entry con
    el mismo filtro de volatilidad.
    Salida cuando |z| cruza hacia zero por debajo de z_exit, o al llegar a
    hold_max barras en posición.
    """
    ind = indicators(df_a, df_b, z_win, vol_win, z_entry, z_exit, hold_max)
    idx = ind.index
    n = len(idx)

    # Copias explícitas de solo-lectura: nunca se escribe sobre estos
    # arrays, solo se leen valor a valor dentro del bucle causal.
    zscore = ind["zscore"].to_numpy(copy=True)
    vol_realized = ind["vol_realized"].to_numpy(copy=True)
    vol_median = ind["vol_median"].to_numpy(copy=True)

    # Arrays de salida recién asignados: siempre son escribibles.
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        z = zscore[i]
        v = vol_realized[i]
        vm = vol_median[i]

        if np.isnan(z) or np.isnan(v) or np.isnan(vm):
            continue

        if state == 0:
            if z <= -z_entry and v > vm:
                state = 1
                entry_i = i
                entries_long[i] = True
            elif z >= z_entry and v > vm:
                state = -1
                entry_i = i
                entries_short[i] = True

        elif state == 1:
            held = i - entry_i
            if z >= -z_exit or held >= hold_max:
                exits_long[i] = True
                state = 0
                entry_i = -1

        elif state == -1:
            held = i - entry_i
            if z <= z_exit or held >= hold_max:
                exits_short[i] = True
                state = 0
                entry_i = -1

    entries_long_s = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long_s = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short_s = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short_s = pd.Series(exits_short, index=idx, name="exits_short")

    # Realinear con el índice original de df_a por si hubiera barras no
    # comunes entre los dos instrumentos (se rellenan como False, no hay
    # señal cuando falta información).
    entries_long_s = entries_long_s.reindex(df_a.index, fill_value=False)
    exits_long_s = exits_long_s.reindex(df_a.index, fill_value=False)
    entries_short_s = entries_short_s.reindex(df_a.index, fill_value=False)
    exits_short_s = exits_short_s.reindex(df_a.index, fill_value=False)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s