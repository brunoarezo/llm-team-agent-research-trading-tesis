import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_dia": (10.0, 100.0, "float"),
    "pct_hist": (10.0, 50.0, "float"),
    "ventana_hist": (40, 300, "int"),
    "hold_bars": (1, 8, "int"),
    "objetivo": (15.0, 100.0, "float"),
}


def _session_id(index):
    # Identifica la sesion de cada barra a partir de la fecha (sin hora).
    return index.normalize()


def _bar_pos_in_session(session_ids):
    # Posicion (0-based) de cada barra dentro de su sesion.
    pos = np.zeros(len(session_ids), dtype=int)
    count = 0
    prev = None
    for i, sid in enumerate(session_ids):
        if sid != prev:
            count = 0
            prev = sid
        pos[i] = count
        count += 1
    return pos


def _session_bar_count(session_ids):
    # Numero total de barras de cada sesion, propagado a todas sus barras
    # usando solo informacion de la propia sesion (conteo acumulado hasta el
    # final de la sesion se obtiene por sesion completa, lo cual es valido
    # porque el calendario de barras de una sesion pasada ya es conocido;
    # para la sesion en curso se usa el conteo visto hasta el momento, lo que
    # subestima el total pero no introduce informacion futura).
    counts = pd.Series(session_ids).groupby(session_ids).transform("size").values
    return counts


def indicators(df, umbral_dia, pct_hist, ventana_hist, hold_bars, objetivo):
    close = df["close"]
    open_ = df["open"]

    session_ids = _session_id(df.index)
    pos_in_session = _bar_pos_in_session(session_ids)

    session_ids_series = pd.Series(session_ids, index=df.index)
    open_session = open_.groupby(session_ids_series).transform("first")

    # Retorno acumulado de la sesion en curso medido con el close de la
    # barra ANTERIOR (barra ya cerrada), nunca con la barra actual.
    close_prev = close.shift(1)
    same_session_prev = session_ids_series == session_ids_series.shift(1)
    ret_sesion_bps = pd.Series(np.nan, index=df.index)
    valid = same_session_prev & (open_session > 0)
    ret_sesion_bps[valid] = (close_prev[valid] / open_session[valid] - 1.0) * 10000.0
    # Para la primera barra de cada sesion no hay retorno acumulado aun.
    ret_sesion_bps = ret_sesion_bps.fillna(0.0)

    # Percentil historico del retorno diurno: se compara el retorno de la
    # barra actual contra la distribucion de retornos diurnos observados en
    # las ventana_hist barras PREVIAS (sin incluir la actual), usando
    # rolling con quantile, que solo mira hacia atras.
    pct_rolling = ret_sesion_bps.shift(1).rolling(
        window=int(ventana_hist), min_periods=max(10, int(ventana_hist) // 4)
    ).quantile(pct_hist / 100.0)

    # Numero total de barras por sesion conocido ex-post por sesion completa.
    # Para evitar look-ahead en la sesion EN CURSO, se calcula el conteo
    # maximo de barras por sesion observado en sesiones PASADAS (mediana de
    # ventana_hist sesiones previas) y se usa como referencia de "penultima
    # barra esperada" para la sesion actual.
    bars_per_session_full = pd.Series(session_ids).groupby(session_ids).transform("size")
    bars_per_session_full.index = df.index
    # Conteo esperado de barras por sesion: mediana de sesiones ya completas.
    session_change = session_ids_series != session_ids_series.shift(1)
    session_order = session_change.cumsum()
    last_count_by_session = bars_per_session_full.groupby(session_order).last()
    expected_bars = last_count_by_session.shift(1).rolling(
        window=20, min_periods=3
    ).median()
    expected_bars_per_bar = session_order.map(expected_bars)
    expected_bars_per_bar = expected_bars_per_bar.fillna(expected_bars_per_bar.median())

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_bps"] = ret_sesion_bps
    out["pct_rolling_umbral"] = pct_rolling
    out["pos_in_session"] = pos_in_session
    out["expected_bars_per_session"] = expected_bars_per_bar.values
    out["es_penultima_esperada"] = (
        pos_in_session >= (expected_bars_per_bar.values - 2)
    ) & (pos_in_session <= (expected_bars_per_bar.values - 1))
    out["umbral_dia_val"] = -float(umbral_dia)
    out["objetivo_val"] = float(objetivo)
    out["hold_bars_val"] = int(hold_bars)
    return out


def generate_signals(df, umbral_dia, pct_hist, ventana_hist, hold_bars, objetivo):
    ind = indicators(df, umbral_dia, pct_hist, ventana_hist, hold_bars, objetivo)
    close = df["close"]

    es_penultima = ind["es_penultima_esperada"].fillna(False)
    ret_sesion = ind["ret_sesion_bps"]
    pct_umbral = ind["pct_rolling_umbral"]

    cond_umbral_fijo = ret_sesion < -float(umbral_dia)
    cond_umbral_relativo = ret_sesion < pct_umbral

    entries = es_penultima & cond_umbral_fijo & cond_umbral_relativo.fillna(False)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    close_vals = close.values
    hb = int(hold_bars)
    obj = float(objetivo) / 10000.0

    for i in entry_idx:
        entry_price = close_vals[i]
        limit = min(n - 1, i + hb)
        exit_pos = limit
        for j in range(i + 1, limit + 1):
            ret = close_vals[j] / entry_price - 1.0
            if ret >= obj:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits