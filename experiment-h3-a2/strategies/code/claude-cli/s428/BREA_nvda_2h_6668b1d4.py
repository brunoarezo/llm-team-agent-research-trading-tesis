import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_rango": (1, 5, "int"),
    "empuje_min_atr": (0.0, 0.4, "float"),
    "hold_barras": (1, 6, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _first_bar_mask(session_ids):
    return session_ids != session_ids.shift(1)


def _daily_high(df, session_ids):
    # Maximo high por dia de sesion
    return df["high"].groupby(session_ids).transform("max")


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, dias_rango, empuje_min_atr, hold_barras):
    session_ids = _session_id(df.index)
    is_first_bar = _first_bar_mask(session_ids)

    # Maximo diario de cada sesion completa (usando el high de todas las barras del dia)
    daily_high = _daily_high(df, session_ids)
    # Serie unica por dia (se repite en todas las barras del dia, pero nos interesa
    # el valor por sesion para luego desplazarlo entre dias completos)
    daily_high_by_session = daily_high.groupby(session_ids).transform("first")

    # Para cada sesion, el maximo de los "dias_rango" dias ANTERIORES completos.
    # Construimos una serie a nivel de dia (una fila por sesion) y la desplazamos.
    unique_sessions = session_ids.drop_duplicates()
    daily_high_per_day = pd.Series(
        [daily_high_by_session[session_ids == s].iloc[0] for s in unique_sessions],
        index=unique_sessions.values,
    )
    rango_max = daily_high_per_day.rolling(window=dias_rango, min_periods=dias_rango).max()
    # Desplazamos una sesion para excluir el dia en curso (solo dias previos completos)
    rango_max_prev = rango_max.shift(1)

    # Mapeamos ese valor por-dia a cada barra segun su sesion
    map_rango_max = session_ids.map(rango_max_prev)

    atr = _atr(df, periodo=14)

    close = df["close"]
    distancia = close - map_rango_max
    empuje_atr = distancia / atr

    out = pd.DataFrame(
        {
            "is_first_bar": is_first_bar.astype(float),
            "prior_days_high": map_rango_max,
            "atr14": atr,
            "distancia_a_maximo": distancia,
            "empuje_en_atr": empuje_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dias_rango, empuje_min_atr, hold_barras):
    ind = indicators(df, dias_rango, empuje_min_atr, hold_barras)
    session_ids = _session_id(df.index)
    is_first_bar = ind["is_first_bar"] == 1.0

    close = df["close"]
    low = df["low"]

    cond_ruptura = close > ind["prior_days_high"]
    cond_empuje = ind["empuje_en_atr"] >= empuje_min_atr
    valid_ref = ind["prior_days_high"].notna() & ind["atr14"].notna()

    entry_signal = is_first_bar & cond_ruptura & cond_empuje & valid_ref

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    n = len(df)
    in_position = False
    entry_idx = None
    entry_low = None

    entry_signal_arr = entry_signal.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_low = low_arr[i]
        else:
            bars_held = i - entry_idx
            stop_hit = close_arr[i] < entry_low
            time_hit = bars_held >= hold_barras
            if stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = None
                entry_low = None

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits