import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf": (0.02, 0.6, "float"),
    "n_atr": (10, 160, "int"),
    "m_target": (0.2, 3.0, "float"),
    "s_stop": (0.4, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, buf, n_atr, m_target, s_stop):
    idx = df.index
    hour = idx.hour

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    session_date = pd.Series(idx.normalize(), index=idx)

    is_open_block = (hour == 16)
    orh_raw = df["high"].where(is_open_block)
    orh_by_day = orh_raw.groupby(session_date).transform(
        lambda s: s.ffill()
    )
    orh = orh_by_day

    is_candidate_bar = (hour == 18) | (hour == 20)

    breakout_level = orh + buf * atr
    range_bar = df["high"] - df["low"]
    expansion_ok = range_bar >= 1.0 * atr

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["orh"] = orh
    out["breakout_level"] = breakout_level
    out["range_bar"] = range_bar
    out["expansion_ok"] = expansion_ok.astype(float)
    out["is_candidate_bar"] = is_candidate_bar.astype(float)
    out["close_minus_level"] = df["close"] - breakout_level
    out["m_target_level"] = m_target * atr
    out["s_stop_level"] = s_stop * atr
    return out


def generate_signals(df, buf, n_atr, m_target, s_stop):
    ind = indicators(df, buf, n_atr, m_target, s_stop)
    idx = df.index
    n = len(idx)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = ind["atr"].values
    orh = ind["orh"].values
    breakout_level = ind["breakout_level"].values
    range_bar = ind["range_bar"].values
    is_candidate = ind["is_candidate_bar"].values.astype(bool)
    hour = idx.hour

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_session_idx = -1  # posicion ordinal de la sesion de entrada
    exit_deadline_idx = -1  # indice de barra donde cerramos por presupuesto de ciclo

    # Precalcular indices de barras de las 20:00, para encontrar el cierre
    # de la barra de las 20:00 de la sesion SIGUIENTE a la de entrada.
    is_2000 = (hour == 20)
    two_pm_indices = np.where(is_2000)[0]

    def find_exit_deadline(entry_idx):
        # Buscar la siguiente barra de 20:00 estrictamente despues de entry_idx
        # (cierre de la sesion de entrada) y luego la SIGUIENTE a esa (sesion siguiente).
        later = two_pm_indices[two_pm_indices > entry_idx]
        if len(later) < 2:
            if len(later) == 1:
                return later[0]
            return n - 1
        return later[1]

    for i in range(n):
        if not in_position:
            if is_candidate[i] and not np.isnan(atr[i]) and not np.isnan(orh[i]) and atr[i] > 0:
                level = breakout_level[i]
                cond_break = close[i] > level
                cond_expansion = range_bar[i] >= 1.0 * atr[i]
                if cond_break and cond_expansion:
                    entries[i] = True
                    in_position = True
                    entry_price = close[i]
                    exit_deadline_idx = find_exit_deadline(i)
        else:
            target_level = entry_price + m_target * atr[i] if not np.isnan(atr[i]) else np.nan
            stop_level = entry_price - s_stop * atr[i] if not np.isnan(atr[i]) else np.nan

            hit_target = (not np.isnan(target_level)) and (close[i] >= target_level)
            hit_stop = (not np.isnan(stop_level)) and (close[i] <= stop_level)
            hit_deadline = (i >= exit_deadline_idx)

            if hit_target or hit_stop or hit_deadline:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                exit_deadline_idx = -1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s