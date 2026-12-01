import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (7, 14, "int"),
    "hold_bars": (2, 12, "int"),
    "atr_period": (5, 30, "int"),
    "k_atr": (1.0, 3.0, "float"),
    "session_end_hour": (14, 21, "int"),
}


def indicators(df, entry_hour, hold_bars, atr_period, k_atr, session_end_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range clásico, usando solo el cierre previo (dato cerrado)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    # ATR "hasta la barra previa": no incluye la barra en curso
    atr_prev = atr.shift(1)

    rango_barra = high - low
    rango_previo = rango_barra.shift(1)

    ratio_rango_atr = rango_previo / atr_prev

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["rango_previo"] = rango_previo
    out["ratio_rango_atr"] = ratio_rango_atr
    out["hour"] = hour
    out["dow"] = dow
    return out


def generate_signals(df, entry_hour, hold_bars, atr_period, k_atr, session_end_hour):
    ind = indicators(df, entry_hour, hold_bars, atr_period, k_atr, session_end_hour)

    n = len(df)

    # miércoles=2, jueves=3 (día del informe EIA + réplica del día siguiente)
    dia_valido = ind["dow"].isin([2, 3])
    hora_entrada = ind["hour"] == entry_hour
    no_extremo = ind["ratio_rango_atr"] < k_atr

    entradas_bool = (dia_valido & hora_entrada & no_extremo).fillna(False)
    entries = entradas_bool.copy()
    exits = pd.Series(False, index=df.index)

    dates = df.index.normalize()
    hours = ind["hour"].to_numpy()
    positions = np.arange(n)
    entry_positions = np.where(entradas_bool.to_numpy())[0]

    for i in entry_positions:
        day = dates[i]
        same_day_mask = (dates == day) & (positions > i)
        same_day_positions = positions[same_day_mask]
        if len(same_day_positions) == 0:
            continue

        if len(same_day_positions) >= hold_bars:
            pos_by_hold = same_day_positions[hold_bars - 1]
        else:
            pos_by_hold = same_day_positions[-1]

        session_end_hits = same_day_positions[hours[same_day_positions] >= session_end_hour]
        if len(session_end_hits) > 0:
            pos_by_session = session_end_hits[0]
            exit_pos = min(pos_by_hold, pos_by_session)
        else:
            exit_pos = pos_by_hold

        exits.iloc[exit_pos] = True

    return entries, exits