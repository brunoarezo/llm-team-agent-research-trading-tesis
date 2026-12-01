import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_break": (0.02, 0.4, "float"),
    "atr_period": (10, 40, "int"),
    "open_bars": (2, 8, "int"),
    "hold_bars": (4, 16, "int"),
    "vol_lookback": (10, 40, "int"),
}


def _session_id(index):
    # Cada sesión europea "empieza" a las 21:00 UTC del día previo y
    # termina a las 20:59 UTC del día en curso. Asignamos a cada barra
    # el id de sesión al que pertenece (fecha del día de apertura de Xetra).
    shifted = index - pd.Timedelta(hours=21)
    return shifted.normalize()


def _night_range_mask(index):
    # Barras que forman parte del rango nocturno: entre 21:00 UTC del
    # día previo y 06:59 UTC (excluye 07:00 en adelante).
    hour = index.hour
    return (hour >= 21) | (hour < 7)


def _morning_window_mask(index, open_bars):
    # Ventana de entrada: desde las 07:00 UTC hasta OPEN_BARS barras de 30min
    # después (aprox. hasta las 09:00 UTC si open_bars=4).
    hour = index.hour
    minute = index.minute
    minutes_since_seven = (hour - 7) * 60 + minute
    return (minutes_since_seven >= 0) & (minutes_since_seven < open_bars * 30)


def indicators(df, k_break, atr_period, open_bars, hold_bars, vol_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    session = _session_id(df.index)
    night_mask = _night_range_mask(df.index)

    # ATR clásico (Wilder simplificado con media móvil simple) usando solo
    # datos ya cerrados hasta la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Rango nocturno y volumen de tics nocturno, calculados por sesión
    # usando solo barras nocturnas de esa sesión (no futuras).
    night_high = pd.Series(np.where(night_mask, high, np.nan), index=df.index)
    night_low = pd.Series(np.where(night_mask, low, np.nan), index=df.index)
    night_vol = pd.Series(np.where(night_mask, volume, 0.0), index=df.index)

    grp_high = night_high.groupby(session)
    grp_low = night_low.groupby(session)
    grp_vol = night_vol.groupby(session)

    # cummax/cummin/cumsum dentro de cada sesión: en cada barra nocturna
    # refleja lo acumulado hasta esa barra (no toda la sesión completa),
    # lo cual es correcto porque durante la noche no operamos igualmente.
    # Para las barras de la mañana necesitamos el valor FINAL de la noche,
    # es decir el máximo acumulado en la última barra nocturna de la sesión.
    night_high_running = grp_high.cummax()
    night_low_running = grp_low.cummin()
    night_vol_running = grp_vol.cumsum()

    # El valor "final" de la noche es el último válido antes de las 07:00.
    # Como night_mask es False a partir de las 07:00, propagamos hacia
    # adelante (ffill) el último valor nocturno acumulado dentro de cada
    # sesión: esto usa solo información pasada (barras nocturnas ya
    # ocurridas), nunca futura.
    night_high_running_masked = night_high_running.where(night_mask)
    night_low_running_masked = night_low_running.where(night_mask)
    night_vol_running_masked = night_vol_running.where(night_mask)

    night_high_final = night_high_running_masked.groupby(session).ffill()
    night_low_final = night_low_running_masked.groupby(session).ffill()
    night_vol_final = night_vol_running_masked.groupby(session).ffill()

    # Mediana del volumen nocturno final de las últimas vol_lookback
    # sesiones PREVIAS (excluyendo la sesión actual, para no usar
    # información que todavía se está formando en la propia noche que
    # se evalúa). Construimos una serie por sesión con el volumen nocturno
    # total final de cada sesión y desplazamos una sesión hacia atrás.
    session_night_vol = night_vol_final.groupby(session).transform("last")
    # Serie única por sesión (una fila por sesión, en orden temporal)
    per_session_vol = night_vol_final.groupby(session).last()
    per_session_vol_median = per_session_vol.rolling(
        vol_lookback, min_periods=vol_lookback
    ).median()
    # La mediana relevante para la sesión actual usa solo sesiones previas.
    per_session_vol_median_prev = per_session_vol_median.shift(1)
    # Reexpandimos a nivel de barra.
    night_vol_median_prev = session.map(per_session_vol_median_prev)
    night_vol_median_prev = pd.Series(night_vol_median_prev.values, index=df.index)

    morning_mask = pd.Series(
        _morning_window_mask(df.index, open_bars), index=df.index
    )

    breakout_level = night_high_final + k_break * atr
    midpoint = (night_high_final + night_low_final) / 2.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["night_high"] = night_high_final
    out["night_low"] = night_low_final
    out["night_vol"] = night_vol_final
    out["night_vol_median_prev"] = night_vol_median_prev
    out["breakout_level"] = breakout_level
    out["midpoint"] = midpoint
    out["morning_window"] = morning_mask.astype(float)
    out["session_id"] = session.astype("int64", errors="ignore") if False else pd.factorize(session)[0]
    return out


def generate_signals(df, k_break, atr_period, open_bars, hold_bars, vol_lookback):
    close = df["close"]
    ind = indicators(df, k_break, atr_period, open_bars, hold_bars, vol_lookback)

    session = _session_id(df.index)

    breakout_ok = close > ind["breakout_level"]
    quality_ok = ind["night_vol"] < ind["night_vol_median_prev"]
    in_window = ind["morning_window"] > 0
    valid_levels = ind["night_high"].notna() & ind["night_low"].notna() & ind["night_vol_median_prev"].notna()

    raw_entry = breakout_ok & quality_ok & in_window & valid_levels

    # Solo una entrada por sesión/día: nos quedamos con la primera barra
    # verdadera de raw_entry dentro de cada sesión.
    entries = raw_entry & (~raw_entry.groupby(session).cumsum().shift(1).fillna(0).astype(bool))
    entries = entries.fillna(False)

    # --- Construcción de salidas ---
    n = len(df)
    exits = pd.Series(False, index=df.index)

    hour = df.index.hour
    minute = df.index.minute
    is_eod_cutoff = (hour == 15) & (minute >= 30)

    entry_positions = np.flatnonzero(entries.values)
    session_arr = session.values

    for pos in entry_positions:
        entry_session = session_arr[pos]
        # (b) transcurridas hold_bars barras desde la entrada
        exit_pos_time = min(pos + hold_bars, n - 1)

        # (a) corte de las 15:30 UTC: buscamos la primera barra >= pos
        # dentro de la misma sesión donde is_eod_cutoff es True.
        exit_pos_cutoff = None
        for j in range(pos, n):
            if session_arr[j] != entry_session:
                exit_pos_cutoff = j - 1 if j - 1 >= pos else pos
                break
            if is_eod_cutoff[j]:
                exit_pos_cutoff = j
                break
        if exit_pos_cutoff is None:
            exit_pos_cutoff = n - 1

        # (c) stop: primera barra desde pos donde close < midpoint
        midpoint_val = ind["midpoint"].iloc[pos]
        exit_pos_stop = None
        for j in range(pos, n):
            if session_arr[j] != entry_session:
                break
            if close.iloc[j] < midpoint_val:
                exit_pos_stop = j
                break

        candidates = [exit_pos_time, exit_pos_cutoff]
        if exit_pos_stop is not None:
            candidates.append(exit_pos_stop)
        final_exit = min(candidates)
        final_exit = min(final_exit, n - 1)
        exits.iloc[final_exit] = True

    return entries, exits