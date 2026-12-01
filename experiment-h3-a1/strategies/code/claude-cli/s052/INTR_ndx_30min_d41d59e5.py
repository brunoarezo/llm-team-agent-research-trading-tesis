import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_min": (0.5, 0.95, "float"),
    "rango_min": (0.5, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _session_hour_number(idx):
    # Número de barra de 30min dentro del día (0,1,2,...) usando el índice temporal.
    minutes = idx.hour * 60 + idx.minute
    day_start = minutes - minutes.min()
    return minutes, day_start


def indicators(df, pos_min, rango_min, atr_n, hold_bars, stop_atr):
    idx = df.index
    dates = idx.normalize()

    # True Range y ATR (usando solo información pasada: shift(1) en el close previo).
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Identificar la primera barra de cada sesión (día calendario) según el orden de aparición.
    day_group = dates
    bar_seq = df.groupby(day_group).cumcount()  # 0 = primera barra del día, 1 = segunda, ...
    is_first_bar = bar_seq == 0

    # Datos de la "primera hora" = primera barra de 30min de la sesión (asumiendo timeframe 30min,
    # una barra de 30min ya representa la apertura; usamos high/low/close de esa barra como rango
    # de la primera hora de referencia). Propagamos hacia adelante dentro del mismo día sin usar
    # información futura: el valor de la primera barra queda fijo una vez calculado y se repite
    # (ffill) para las barras siguientes del mismo día.
    first_high = df["high"].where(is_first_bar).groupby(day_group).ffill()
    first_low = df["low"].where(is_first_bar).groupby(day_group).ffill()
    first_close = df["close"].where(is_first_bar).groupby(day_group).ffill()

    rango_primera_hora = first_high - first_low
    pos_cierre = (first_close - first_low) / rango_primera_hora.replace(0, np.nan)

    # ATR de referencia: el valor de ATR en la barra donde se completa la primera hora (fijo, ffill)
    atr_first = atr.where(is_first_bar).groupby(day_group).ffill()

    rango_relativo = rango_primera_hora / atr_first.replace(0, np.nan)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar.astype(int)
    out["bar_seq"] = bar_seq
    out["first_high"] = first_high
    out["first_low"] = first_low
    out["first_close"] = first_close
    out["rango_primera_hora"] = rango_primera_hora
    out["pos_cierre"] = pos_cierre
    out["atr_first"] = atr_first
    out["rango_relativo"] = rango_relativo
    return out


def generate_signals(df, pos_min, rango_min, atr_n, hold_bars, stop_atr):
    ind = indicators(df, pos_min, rango_min, atr_n, hold_bars, stop_atr)
    idx = df.index
    dates = idx.normalize()
    day_group = dates

    bar_seq = ind["bar_seq"]
    pos_cierre = ind["pos_cierre"]
    rango_relativo = ind["rango_relativo"]

    # Última barra de la sesión (por día calendario), para cierre forzoso.
    last_bar_of_day = bar_seq.groupby(day_group).transform("max")
    is_last_bar = bar_seq == last_bar_of_day

    # Condición de entrada: se evalúa en la barra siguiente a la primera hora (bar_seq == 1),
    # usando los valores de pos_cierre/rango_relativo ya conocidos al cierre de la barra 0.
    setup_ok = (pos_cierre > pos_min) & (rango_relativo > rango_min)
    entry_bar = bar_seq == 1

    entries = (entry_bar & setup_ok).fillna(False)
    entries = entries.reindex(idx, fill_value=False)

    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_first_arr = ind["atr_first"].to_numpy()
    last_bar_arr = is_last_bar.to_numpy()

    for pos in entry_positions:
        entry_price = close[pos]
        atr_ref = atr_first_arr[pos]
        stop_level = entry_price - stop_atr * atr_ref if not np.isnan(atr_ref) else -np.inf

        exit_pos = None
        # Recorremos hacia adelante desde la barra siguiente a la entrada.
        for j in range(pos + 1, n):
            if low[j] <= stop_level:
                exit_pos = j
                break
            if last_bar_arr[j]:
                exit_pos = j
                break
            if (j - pos) >= hold_bars:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits