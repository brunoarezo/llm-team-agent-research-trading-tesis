import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_larga": (100, 750, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "slope_max": (0.05, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "stop_z": (2.0, 5.0, "float"),
}


def _spread_stats(df_a, df_b, ma_larga):
    """Construye el spread s_t y sus estadisticos de ancla (media y desv.
    estandar largas), usando en cada barra t solo datos hasta t-1 para
    la media/desviacion (shift(1)) y el propio close_t para s_t."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    s = np.log(close_a) + np.log(close_b)

    ma_larga = int(ma_larga)
    ma = s.rolling(window=ma_larga, min_periods=ma_larga).mean()
    sd = s.rolling(window=ma_larga, min_periods=ma_larga).std(ddof=0)

    # Ancla y desviacion tal como se conocian al cierre de la barra anterior.
    ma_prev = ma.shift(1)
    sd_prev = sd.shift(1)

    d = s - ma_prev
    z = d / sd_prev

    # Pendiente del ancla sobre las ultimas ma_larga/4 barras, en unidades
    # de desviacion (drift total del ancla normalizado por sd_prev).
    slope_window = max(int(ma_larga / 4), 2)
    slope = ma_prev - ma_prev.shift(slope_window)
    slope_z = slope / sd_prev

    return pd.DataFrame(
        {
            "s": s,
            "ma": ma_prev,
            "sd": sd_prev,
            "d": d,
            "z": z,
            "slope": slope,
            "slope_z": slope_z,
        },
        index=idx,
    )


def indicators(df_a, df_b, ma_larga, entry_z, slope_max, hold_max, stop_z):
    return _spread_stats(df_a, df_b, ma_larga)


def generate_signals(df_a, df_b, ma_larga, entry_z, slope_max, hold_max, stop_z):
    stats = _spread_stats(df_a, df_b, ma_larga)
    idx = stats.index
    n = len(idx)

    z = stats["z"].to_numpy()
    slope_z = stats["slope_z"].to_numpy()

    valid = ~(np.isnan(z) | np.isnan(slope_z))

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    entry_bar = -1

    for t in range(n):
        if not valid[t]:
            continue

        zt = z[t]
        slope_ok = abs(slope_z[t]) < slope_max

        if position == 0:
            if slope_ok and zt < -entry_z:
                entries_long[t] = True
                position = 1
                entry_bar = t
            elif slope_ok and zt > entry_z:
                entries_short[t] = True
                position = -1
                entry_bar = t

        elif position == 1:
            hold_bars = t - entry_bar
            if zt >= 0.0 or zt < -stop_z or hold_bars >= hold_max:
                exits_long[t] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            hold_bars = t - entry_bar
            if zt <= 0.0 or zt > stop_z or hold_bars >= hold_max:
                exits_short[t] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto