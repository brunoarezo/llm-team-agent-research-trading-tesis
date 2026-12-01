import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "umbral_ret": (-0.02, 0.02, "float"),
    "hold_bars": (4, 48, "int"),
    "k_stop": (0.5, 4.0, "float"),
    "n_atr": (5, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, umbral_ret, hold_bars, k_stop, n_atr):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Retorno de la sesion del viernes previo (dia dow==4), ya cerrado.
    is_friday = (dow == 4)
    friday_close = df["close"].where(is_friday)
    friday_open = df["open"].where(is_friday)
    # Ultimo cierre y apertura conocidos del viernes en curso, propagados hacia adelante
    # solo con datos ya observados (ffill no mira al futuro).
    last_friday_close = friday_close.ffill()
    last_friday_open = friday_open.ffill()
    friday_session_ret = (last_friday_close - last_friday_open) / last_friday_open

    is_monday = (dow == 0)
    is_entry_hour = (hour >= hora_entrada)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["true_range"] = tr
    out["friday_session_ret"] = friday_session_ret
    out["is_monday"] = is_monday.astype(int)
    out["is_entry_hour"] = is_entry_hour.astype(int)
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, k_stop, n_atr):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, k_stop, n_atr)
    n = len(df)

    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    is_monday = dow == 0
    is_entry_hour = hour >= hora_entrada

    # La primera barra del lunes con hora >= hora_entrada: marcar solo la primera
    # ocurrencia por cada lunes (fecha calendario) para no reentrar cada hora.
    monday_date = pd.Series(np.where(is_monday, idx.date, None), index=idx)
    candidate = is_monday & is_entry_hour
    candidate_series = pd.Series(candidate, index=idx)

    # Para cada dia lunes, detectar la primera barra candidata: usamos groupby por fecha
    # solo entre las candidatas, tomando cummax de "ya visto" dentro del dia.
    first_of_day = pd.Series(False, index=idx)
    seen_dates = {}
    monday_dates = monday_date.values
    cand_vals = candidate_series.values
    for i in range(n):
        d = monday_dates[i]
        if d is None:
            continue
        if not cand_vals[i]:
            continue
        if d not in seen_dates:
            seen_dates[d] = True
            first_of_day.iloc[i] = True

    friday_ret_ok = ind["friday_session_ret"] < umbral_ret
    # El valor 0 en umbral_ret actua como umbral literal (comparacion normal), no como
    # "sin filtro"; si friday_session_ret es NaN (aun no hubo viernes previo), no entra.
    friday_ret_ok = friday_ret_ok.fillna(False)

    entries = pd.Series(first_of_day.values & friday_ret_ok.values, index=idx)

    atr = ind["atr"]
    close = df["close"]
    low = df["low"]

    exits = pd.Series(False, index=idx)

    entry_positions = np.where(entries.values)[0]
    n_idx = n
    for pos in entry_positions:
        entry_price = close.iloc[pos]
        atr_at_entry = atr.iloc[pos]
        stop_level = entry_price - k_stop * atr_at_entry if not np.isnan(atr_at_entry) else -np.inf

        target_pos = pos + hold_bars
        exit_pos = None
        end_scan = min(target_pos, n_idx - 1)
        for j in range(pos + 1, end_scan + 1):
            if low.iloc[j] < stop_level:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = min(target_pos, n_idx - 1)

        exits.iloc[exit_pos] = True

    return entries, exits