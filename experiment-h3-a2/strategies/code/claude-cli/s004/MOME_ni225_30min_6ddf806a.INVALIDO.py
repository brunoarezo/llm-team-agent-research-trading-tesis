import pandas as pd
import numpy as np
import math

# NOTA: se asume que el índice del DataFrame está en hora local del mercado
# (JST) y contiene únicamente barras dentro del horario de negociación del
# Nikkei (sin barras nocturnas). La sesión regular termina ~15:00 JST, por lo
# que la última barra de 30min regular arranca a las 14:30. Este horario es
# un dato estructural del mercado (conocido de antemano, no derivado de datos
# futuros), no un parámetro libre.
SESSION_LAST_BAR_TIME = pd.Timestamp("14:30:00").time()

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),      # longitud del ATR usado para normalizar el hueco
    "gap_min": (0.05, 1.5, "float"),  # hueco mínimo (en unidades de ATR) para entrar
    "gap_max": (1.5, 6.0, "float"),   # hueco máximo (en unidades de ATR) para entrar
    "hold_bars": (1, 12, "int"),      # nº máx. de barras de 30min en la posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)  # shift entero (posicional), sin freq
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _session_day_code(df):
    # Etiqueta de sesión por barra, usando solo la marca temporal de la propia
    # barra (nunca datos de barras futuras).
    day = pd.Series(df.index.date, index=df.index)
    codes = pd.Series(pd.factorize(day)[0], index=df.index).astype(float)
    return day, codes


def indicators(df, atr_len, gap_min, gap_max, hold_bars):
    day, day_code = _session_day_code(df)
    prev_day = day.shift(1)  # shift entero, no requiere freq en el índice
    is_session_start = (day != prev_day) & prev_day.notna()

    prev_close = df["close"].shift(1)
    tr = _true_range(df)
    atr = tr.rolling(window=atr_len, min_periods=atr_len).mean()

    gap_price = df["open"] - prev_close
    norm_gap = gap_price / atr

    time_of_day = pd.Series(df.index.time, index=df.index)
    is_session_end_window = (time_of_day >= SESSION_LAST_BAR_TIME).astype(float)

    out = pd.DataFrame(index=df.index)
    out["day_code"] = day_code
    out["is_session_start"] = is_session_start.astype(float)
    out["atr"] = atr
    out["gap_price"] = gap_price
    out["norm_gap"] = norm_gap
    out["close_above_open"] = (df["close"] > df["open"]).astype(float)
    out["is_session_end_window"] = is_session_end_window
    return out


def generate_signals(df, atr_len, gap_min, gap_max, hold_bars):
    ind = indicators(df, atr_len, gap_min, gap_max, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_start = ind["is_session_start"].to_numpy().astype(bool)
    norm_gap = ind["norm_gap"].to_numpy()
    close_above_open = ind["close_above_open"].to_numpy().astype(bool)
    day_code = ind["day_code"].to_numpy()
    is_session_end_window = ind["is_session_end_window"].to_numpy().astype(bool)

    low = df["low"].to_numpy()

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    entry_day = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = low[i] < entry_low
            time_exit = bars_held >= hold_bars
            session_over = is_session_end_window[i]
            day_changed = day_code[i] != entry_day  # red de seguridad causal

            if hit_stop or time_exit or session_over or day_changed:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                entry_day = np.nan
                continue  # no reevaluar entrada en la misma barra del cierre

        if (not in_position) and is_start[i]:
            g = norm_gap[i]
            if (
                np.isfinite(g)
                and g > gap_min
                and g <= gap_max
                and close_above_open[i]
            ):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_low = low[i]
                entry_day = day_code[i]

    return entries, exits