import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_tras_apertura": (1, 5, "int"),
    "pos_umbral": (0.15, 0.45, "float"),
    "vol_max": (0.8, 1.6, "float"),
    "hold_bars": (2, 8, "int"),
}


def _session_day(index):
    return index.normalize()


def indicators(df, barras_tras_apertura, pos_umbral, vol_max, hold_bars):
    day = _session_day(df.index)

    # Niveles de la sesión en curso (acumulados dentro del día, sin mirar al futuro)
    sess_high = df["high"].groupby(day).cummax()
    sess_low = df["low"].groupby(day).cummin()
    sess_close = df["close"]

    # Último valor de cada sesión ya cerrada (close de la última barra del día)
    daily_close = df["close"].groupby(day).last()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_range = (daily_high - daily_low).replace(0, np.nan)

    # Posicion del cierre dentro del rango de la sesion D-1, acotada 0..1
    pos_cierre_daily = (daily_close - daily_low) / daily_range

    # ATR diario aproximado por el rango de la sesion (high-low), sin usar futuro
    daily_tr = daily_high - daily_low
    atr_short = daily_tr.rolling(10, min_periods=10).mean()
    atr_long = daily_tr.rolling(60, min_periods=60).mean()
    vol_rel_daily = atr_short / atr_long.replace(0, np.nan)

    # Desplazamos un dia (estos valores quedan disponibles solo a partir del dia siguiente,
    # es decir, se usan para operar en D con datos materializados de D-1)
    pos_cierre_prev = pos_cierre_daily.shift(1)
    vol_rel_prev = vol_rel_daily.shift(1)

    # Mapeamos esos valores diarios (referidos a D-1) a cada barra intradiaria del dia D
    pos_cierre = day.map(pos_cierre_prev)
    vol_rel = day.map(vol_rel_prev)

    pos_cierre = pd.Series(pos_cierre, index=df.index)
    vol_rel = pd.Series(vol_rel, index=df.index)

    # Numero de barra dentro de la sesion (0 = primera barra del dia)
    bar_in_session = df.groupby(day).cumcount()

    out = pd.DataFrame(index=df.index)
    out["pos_cierre"] = pos_cierre
    out["vol_rel"] = vol_rel
    out["bar_in_session"] = bar_in_session
    out["sess_high"] = sess_high
    out["sess_low"] = sess_low
    out["sess_close"] = sess_close
    return out


def generate_signals(df, barras_tras_apertura, pos_umbral, vol_max, hold_bars):
    day = _session_day(df.index)
    ind = indicators(df, barras_tras_apertura, pos_umbral, vol_max, hold_bars)

    bar_in_session = ind["bar_in_session"]
    is_entry_bar = bar_in_session == barras_tras_apertura

    cond_pos = ind["pos_cierre"] < pos_umbral
    cond_vol = ind["vol_rel"] < vol_max

    entries = is_entry_bar & cond_pos & cond_vol
    entries = entries.fillna(False)

    # Ultima barra de cada sesion: salida forzada para no cargar overnight
    n_bars_per_day = df.groupby(day).cumcount(ascending=False)
    is_last_bar_of_session = n_bars_per_day == 0

    # Indice de posicion dentro del array para calcular salidas por conteo de barras
    pos_idx = np.arange(len(df))
    entry_positions = pos_idx[entries.values]

    exits = pd.Series(False, index=df.index)
    day_values = day.values
    n = len(df)

    for ep in entry_positions:
        target = ep + hold_bars
        # Buscar el cierre forzado por fin de sesion antes del target, si aplica
        entry_day = day_values[ep]
        exit_pos = None
        limit = min(target, n - 1)
        for i in range(ep + 1, limit + 1):
            if day_values[i] != entry_day:
                # ya cruzamos a otra sesion sin cierre forzado detectado antes: cerrar en la ultima barra de la sesion de entrada
                exit_pos = i - 1
                break
        if exit_pos is None:
            exit_pos = limit
        if exit_pos <= ep:
            exit_pos = min(ep + 1, n - 1)
        exits.iloc[exit_pos] = True

    # Ademas, forzar salida en la ultima barra de la sesion de entrada por si el hold excede la sesion
    # (ya cubierto arriba, pero reforzamos usando is_last_bar_of_session para sesiones muy cortas)
    for ep in entry_positions:
        entry_day = day_values[ep]
        # localizar la ultima barra de esa sesion
        same_day_mask = day_values == entry_day
        last_idx_of_day = np.where(same_day_mask)[0].max()
        if last_idx_of_day > ep:
            exits.iloc[last_idx_of_day] = True

    return entries, exits