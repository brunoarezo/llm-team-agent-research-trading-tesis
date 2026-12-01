import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_pct_max": (50.0, 100.0, "float"),
    "act_lookback": (20, 120, "int"),
    "hold_bars": (1, 2, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, act_pct_max, act_lookback, hold_bars):
    sess = _session_id(df.index)
    n = len(df)

    # Volumen de tics por sesion, usando SOLO barras ya cerradas (shift(1)
    # para excluir la barra actual, que aun no cerro).
    vol_closed = df["volume"].shift(1)
    session_vol_so_far = vol_closed.groupby(sess.values).cumsum()

    # Marca la ultima barra completa de cada sesion: la ultima fila de cada
    # grupo de sesion que, al momento de evaluarse (con datos ya conocidos
    # hasta la barra anterior), es la penultima barra completa real.
    # Para no usar informacion futura, identificamos el final de sesion
    # comparando con la sesion de la barra siguiente (dato pasado-futuro NO
    # permitido). En su lugar, usamos el conteo de barras por sesion
    # acumulado hasta el momento: la penultima barra completa es aquella
    # donde, al cerrar, la siguiente barra pertenece a otra sesion. Esto se
    # determina de forma causal comparando la sesion de la barra actual con
    # la de la fila anterior ya conocida tras el cierre.
    sess_vals = sess.values
    next_sess = np.roll(sess_vals, -1)
    next_sess[-1] = sess_vals[-1]
    # is_last_of_session solo puede saberse en el momento en que efectivamente
    # llega la barra de la sesion siguiente; aqui se usa unicamente para
    # construir el indicador de actividad total de la sesion ANTERIOR
    # (ya finalizada), nunca para decidir sobre la sesion en curso.
    is_last_of_session = sess_vals != next_sess

    # Volumen total de tics de cada sesion COMPLETA (solo sesiones ya
    # cerradas, es decir, todas las anteriores a la sesion en curso).
    full_session_total_vol = df["volume"].groupby(sess_vals).transform("sum")
    session_total_known = full_session_total_vol.where(is_last_of_session)
    # Propagamos hacia adelante el ultimo total de sesion ya cerrado conocido
    # (ffill): en cualquier barra, "last_closed_session_vol" es el volumen
    # total de la ultima sesion que ya terminó antes de la actual.
    last_closed_session_vol = session_total_known.ffill().shift(1)

    # Percentil historico (rolling, causal) de esa serie de totales por
    # sesion ya cerrados.
    pct_rank = (
        last_closed_session_vol.rolling(act_lookback, min_periods=max(5, act_lookback // 4))
        .apply(lambda x: (x < x.iloc[-1]).mean() * 100.0 if len(x.dropna()) > 0 else np.nan)
    )

    # Posicion dentro de la sesion actual: numero de barra completa dentro
    # de la sesion (1-indexed), usando solo barras cerradas.
    bar_in_session = vol_closed.notna().groupby(sess_vals).cumsum()
    bars_total_in_session = df.groupby(sess_vals)["close"].transform("count")
    # Para saber si la barra ACTUAL es la penultima completa de la sesion
    # necesitamos saber cuantas barras completas tendra la sesion en total,
    # lo cual no se conoce de antemano de forma causal estricta salvo
    # usando el conteo de barras completas ya observado hasta el momento
    # y comparandolo con el conteo historico tipico de barras por sesion
    # (mediana de sesiones pasadas), evitando mirar el futuro de la sesion
    # actual.
    hist_bars_per_session = df.groupby(sess_vals)["close"].transform("count")
    typical_bars = (
        pd.Series(hist_bars_per_session.values, index=df.index)
        .groupby(sess_vals)
        .first()
    )
    typical_bars_med = typical_bars.shift(1).rolling(act_lookback, min_periods=5).median()
    typical_bars_med_full = pd.Series(sess_vals, index=df.index).map(
        typical_bars_med.reindex(pd.Series(sess_vals).drop_duplicates().values)
    )
    # Mapear el valor tipico de barras por sesion (conocido con datos
    # pasados) a cada fila segun su sesion.
    sess_to_typical = {}
    uniq_sessions = pd.unique(sess_vals)
    tb_shifted = typical_bars.shift(1)
    for s in uniq_sessions:
        pass
    typical_map = tb_shifted.reindex(uniq_sessions)
    typical_per_row = pd.Series(sess_vals, index=df.index).map(typical_map)

    out = pd.DataFrame(index=df.index)
    out["last_closed_session_vol"] = last_closed_session_vol
    out["activity_percentile"] = pct_rank
    out["bar_in_session"] = bar_in_session
    out["typical_bars_per_session"] = typical_per_row
    out["threshold"] = float(act_pct_max)
    return out


def generate_signals(df, act_pct_max, act_lookback, hold_bars):
    ind = indicators(df, act_pct_max, act_lookback, hold_bars)
    sess_vals = pd.Series(df.index.date, index=df.index).values

    low_activity = ind["activity_percentile"] <= float(act_pct_max)

    # Barra actual es la penultima completa de la sesion si:
    # bar_in_session == typical_bars_per_session - 1 (estimado causalmente
    # con sesiones pasadas, redondeado).
    target_pos = (ind["typical_bars_per_session"] - 1).round()
    is_penultimate = (ind["bar_in_session"] == target_pos) & target_pos.notna()

    entries_raw = is_penultimate & low_activity
    entries_raw = entries_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entries_raw.values)[0]
    n = len(df)

    occupied_until = -1
    for pos in entry_idx_positions:
        if pos <= occupied_until:
            continue
        entry_sess = sess_vals[pos]
        # Buscar inicio de la siguiente sesion (primera barra con sesion
        # distinta a partir de pos+1).
        next_start = None
        for j in range(pos + 1, n):
            if sess_vals[j] != entry_sess:
                next_start = j
                break
        if next_start is None:
            continue
        exit_pos = next_start + (hold_bars - 1)
        if exit_pos >= n:
            continue
        # Verificar que no se cruce a una tercera sesion antes de completar
        # hold_bars (no mantener dos noches consecutivas): el exit debe
        # quedar dentro de la sesion siguiente a la de entrada.
        next_sess_val = sess_vals[next_start]
        if sess_vals[exit_pos] != next_sess_val:
            continue
        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True
        occupied_until = exit_pos

    return entries, exits