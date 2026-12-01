import numpy as np
import pandas as pd

PARAM_SPACE = {
    "buf": (0.05, 0.4, "float"),
    "k_trail": (0.6, 2.5, "float"),
    "n_atr": (56, 160, "int"),
}

_CYCLE_BARS = 12  # presupuesto de ciclo constante, 12 barras de 4h (no optimizable)


def _is_broker_midnight(index):
    # Barra de las 00:00 del broker: nunca operable (ni para entrar ni para salir)
    return pd.Series(index.hour == 0, index=index)


def _weekly_prior_high(df):
    # WH_prev: maximo de todas las barras de la semana de broker ANTERIOR, ya cerrada.
    # Se usa ISO (lunes=0..domingo=6); la semana se identifica por (year, week).
    iso = df.index.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=df.index)

    # Maximo de cada semana (usando solo informacion de esa semana)
    weekly_max = df["high"].groupby(week_key).max()

    # Para cada barra, el maximo de la semana INMEDIATAMENTE anterior a la suya,
    # ya cerrada en su totalidad (nunca la propia semana en curso).
    unique_weeks = week_key.drop_duplicates().tolist()
    prev_week_of = {}
    for i, wk in enumerate(unique_weeks):
        prev_week_of[wk] = unique_weeks[i - 1] if i > 0 else np.nan

    prev_week_key = week_key.map(prev_week_of)
    wh_prev = prev_week_key.map(weekly_max)
    return wh_prev


def _atr(df, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, buf, k_trail, n_atr):
    wh_prev = _weekly_prior_high(df)
    atr_n = _atr(df, n_atr)
    trigger_level = wh_prev + buf * atr_n
    operable = ~_is_broker_midnight(df.index)

    out = pd.DataFrame(
        {
            "wh_prev": wh_prev,
            "atr_n": atr_n,
            "trigger_level": trigger_level,
            "operable": operable.astype(bool),
        },
        index=df.index,
    )
    return out


def generate_signals(df, buf, k_trail, n_atr):
    ind = indicators(df, buf, k_trail, n_atr)
    close = df["close"]
    operable = ind["operable"].values
    trigger_level = ind["trigger_level"].values
    atr_n = ind["atr_n"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_atr = np.nan
    max_close_since_entry = -np.inf
    bars_in_trade = 0

    close_vals = close.values

    for i in range(n):
        if not operable[i]:
            # La barra de las 00:00 nunca se opera: ni entrada ni salida.
            if in_position:
                bars_in_trade += 1
                if close_vals[i] > max_close_since_entry:
                    max_close_since_entry = close_vals[i]
            continue

        if in_position:
            bars_in_trade += 1
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            trail_stop = max_close_since_entry - k_trail * entry_atr
            cycle_expired = bars_in_trade >= _CYCLE_BARS

            if (close_vals[i] < trail_stop) or cycle_expired:
                exits[i] = True
                in_position = False
                entry_atr = np.nan
                max_close_since_entry = -np.inf
                bars_in_trade = 0
            continue

        # Sin posicion abierta: evaluar entrada
        if not in_position:
            level = trigger_level[i]
            atr_val = atr_n[i]
            if np.isfinite(level) and np.isfinite(atr_val) and close_vals[i] > level:
                entries[i] = True
                in_position = True
                entry_atr = atr_val
                max_close_since_entry = close_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits