import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (8, 16, "int"),
    "underperf_thr": (0.001, 0.02, "float"),
    "exit_hour": (6, 14, "int"),
    "take_thr": (0.002, 0.03, "float"),
}


def _build_frame(df_a, df_b):
    """
    Construye el marco común (union de los dos calendarios horarios) con:
      - close_a, close_b: cierres alineados (forward-fill causal para
        cubrir huecos de sesión, p.ej. cuando gdaxi ya cerró y sp500 sigue
        cotizando).
      - open_friday_a / open_friday_b: apertura de la sesión del viernes en
        curso para cada instrumento (conocida desde el primer bar de ese
        viernes, nunca desde el futuro).
      - relative_ret: retorno relativo de A frente a B desde la apertura
        del viernes hasta el bar actual.
    """
    idx = df_a.index.union(df_b.index).sort_values()

    close_a = df_a["close"].reindex(idx).ffill()
    close_b = df_b["close"].reindex(idx).ffill()

    # Apertura de la sesión (primer valor cronológico de cada día), calculada
    # sobre el índice propio de cada instrumento para no contaminarla con el
    # forward-fill del otro instrumento.
    open_a_daily = df_a["open"].groupby(df_a.index.normalize()).transform("first")
    open_b_daily = df_b["open"].groupby(df_b.index.normalize()).transform("first")

    open_friday_a = open_a_daily.reindex(idx).ffill()
    open_friday_b = open_b_daily.reindex(idx).ffill()

    relative_ret = np.log(close_a / open_friday_a) - np.log(close_b / open_friday_b)

    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(
        {
            "close_a": close_a,
            "close_b": close_b,
            "open_friday_a": open_friday_a,
            "open_friday_b": open_friday_b,
            "relative_ret": relative_ret,
            "dow": dow,
            "hour": hour,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, entry_hour, underperf_thr, exit_hour, take_thr):
    frame = _build_frame(df_a, df_b)

    is_friday = frame["dow"] == 4
    in_entry_window = is_friday & (frame["hour"] >= entry_hour)
    cheap_spread = in_entry_window & (frame["relative_ret"] < -underperf_thr)

    is_monday = frame["dow"] == 0
    monday_exit_window = is_monday & (frame["hour"] >= exit_hour)

    frame["is_friday"] = is_friday
    frame["in_entry_window"] = in_entry_window
    frame["cheap_spread_condition"] = cheap_spread.fillna(False)
    frame["monday_exit_window"] = monday_exit_window
    return frame


def generate_signals(df_a, df_b, entry_hour, underperf_thr, exit_hour, take_thr):
    frame = indicators(df_a, df_b, entry_hour, underperf_thr, exit_hour, take_thr)
    idx = frame.index
    n = len(idx)

    relret = frame["relative_ret"].to_numpy()
    dow = frame["dow"].to_numpy()
    hour = frame["hour"].to_numpy()

    # Primer bar de cada viernes en que la condición se cumple (evita
    # re-disparar la entrada cada hora mientras el spread siga barato).
    candidate = frame["cheap_spread_condition"]
    day_key = idx.normalize()
    first_hit = candidate & (candidate.groupby(day_key).cumsum() == 1)
    first_hit_arr = first_hit.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)

    in_pos = False
    entry_val = 0.0

    for i in range(n):
        if in_pos:
            diff = relret[i] - entry_val
            monday_exit = (dow[i] == 0) and (hour[i] >= exit_hour)
            take_profit = np.isfinite(diff) and (diff >= take_thr)
            if take_profit or monday_exit:
                exits_long[i] = True
                in_pos = False
        else:
            if first_hit_arr[i]:
                entries_long[i] = True
                in_pos = True
                entry_val = relret[i] if np.isfinite(relret[i]) else 0.0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto