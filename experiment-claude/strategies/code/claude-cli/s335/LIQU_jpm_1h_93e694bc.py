import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "drop_mult": (1.0, 3.5, "float"),
    "range_quartile": (0.10, 0.40, "float"),
    "hold_bars": (2, 7, "int"),
    "bars_per_session": (5, 9, "int"),
}


def _session_id(index, bars_per_session):
    # Aproximación de sesión: bloques consecutivos de tamaño bars_per_session.
    n = len(index)
    return np.arange(n) // bars_per_session


def indicators(df, vol_lookback, drop_mult, range_quartile, hold_bars, bars_per_session):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    vol = ret.rolling(vol_lookback, min_periods=vol_lookback).std()

    sess = pd.Series(_session_id(df.index, bars_per_session), index=df.index)

    # Extremos del día "ya cerrado" (excluye la barra actual): máximo/mínimo
    # acumulados dentro de la sesión hasta la barra anterior.
    day_high_prev = high.groupby(sess).apply(lambda s: s.shift(1).cummax())
    day_high_prev.index = df.index
    day_low_prev = low.groupby(sess).apply(lambda s: s.shift(1).cummin())
    day_low_prev.index = df.index

    day_range = day_high_prev - day_low_prev
    # Posición del cierre actual dentro del rango del día ya cerrado (previo a esta barra).
    close_pos_in_range = (close - day_low_prev) / day_range.replace(0, np.nan)

    # Umbral de caída anómala.
    drop_threshold = drop_mult * vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol"] = vol
    out["drop_threshold"] = drop_threshold
    out["close_pos_in_range"] = close_pos_in_range
    out["session_id"] = sess.values
    out["bar_in_session"] = df.groupby(sess.values).cumcount().values
    return out


def generate_signals(df, vol_lookback, drop_mult, range_quartile, hold_bars, bars_per_session):
    ind = indicators(df, vol_lookback, drop_mult, range_quartile, hold_bars, bars_per_session)
    close = df["close"]
    n = len(df)

    sess = ind["session_id"].values
    bar_in_sess = ind["bar_in_session"].values

    # Última barra de cada sesión (aproximación: última barra observada de ese session_id,
    # detectada al cambiar de sesión en la barra siguiente). Se calcula sin mirar al futuro:
    # una barra i es "última de su sesión" si la barra i+1 pertenece a otra sesión;
    # esto solo puede evaluarse una vez conocida la barra i+1, por lo que la señal de
    # entrada se coloca en la barra i+1 misma usando datos de la barra i (ya cerrada).
    is_new_session = np.zeros(n, dtype=bool)
    is_new_session[0] = True
    if n > 1:
        is_new_session[1:] = sess[1:] != sess[:-1]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    prev_close_ref = pd.Series(np.nan, index=df.index)  # cierre de la penúltima barra de la sesión previa

    ret_vals = ind["ret"].values
    drop_th_vals = ind["drop_threshold"].values
    pos_vals = ind["close_pos_in_range"].values
    close_vals = close.values

    entry_active_until = -1
    session_end_of_entry = -1
    reversion_target = np.nan

    for i in range(1, n):
        if is_new_session[i]:
            # La barra i-1 fue la última barra de la sesión anterior (ya cerrada).
            j = i - 1
            last_bar_ret = ret_vals[j]
            last_bar_drop_th = drop_th_vals[j]
            last_bar_pos = pos_vals[j]

            valid = (
                not np.isnan(last_bar_ret)
                and not np.isnan(last_bar_drop_th)
                and not np.isnan(last_bar_pos)
            )
            condition = (
                valid
                and last_bar_ret < 0
                and abs(last_bar_ret) > last_bar_drop_th
                and last_bar_pos <= range_quartile
            )

            if condition:
                entries.iloc[i] = True
                entry_active_until = i + hold_bars
                # fin de la sesión de entrada: última barra antes de que cambie session_id de nuevo
                k = i
                while k + 1 < n and not is_new_session[k + 1]:
                    k += 1
                session_end_of_entry = k
                # penúltima barra de la sesión previa: barra j-1
                if j - 1 >= 0 and sess[j - 1] == sess[j]:
                    reversion_target = close_vals[j - 1]
                else:
                    reversion_target = np.nan

        if entry_active_until >= 0 and i <= entry_active_until:
            hit_time = i >= entry_active_until
            hit_session_end = i >= session_end_of_entry
            hit_reversion = (
                not np.isnan(reversion_target) and close_vals[i] >= reversion_target
            )
            if hit_time or hit_session_end or hit_reversion:
                exits.iloc[i] = True
                entry_active_until = -1
                session_end_of_entry = -1
                reversion_target = np.nan

    return entries, exits