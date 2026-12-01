import pandas as pd
import numpy as np

PARAM_SPACE = {
    "desplaz_mult": (0.3, 1.5, "float"),
    "atr_len": (5, 60, "int"),
    "hold_bars": (2, 20, "int"),
    "recup_frac": (0.1, 0.9, "float"),
    "ventana_horas": (4, 12, "int"),
}

# Hora (en la zona horaria del índice del dataframe) en la que se considera
# cerrada la sesión americana de crudo/divisas. Constante fija del modelo,
# no es un parámetro libre porque no afecta el tamaño/forma de la señal,
# solo desplaza el reloj de referencia.
_SESSION_END_HOUR = 17


def _session_R(df, ventana_horas):
    """R = close - open de la ventana de ventana_horas barras que termina en
    la barra de cierre de la sesión americana (hour == _SESSION_END_HOUR).
    El valor queda fijo (ffill) hasta que se calcule el siguiente cierre de
    sesión: nunca usa información de barras futuras."""
    hour = df.index.hour
    close_mask = hour == _SESSION_END_HOUR
    open_lag = df["open"].shift(ventana_horas - 1)
    r_raw = df["close"] - open_lag
    r_at_close = r_raw.where(close_mask)
    r_ffill = r_at_close.ffill()
    return r_ffill


def _daily_atr_hourly(df, atr_len):
    """ATR diario (rango verdadero medio de las últimas atr_len barras
    diarias), proyectado a frecuencia horaria usando solo días COMPLETOS
    anteriores (shift(1) a nivel diario antes de reindexar)."""
    daily = df[["open", "high", "low", "close"]].resample("D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_len).mean()
    # Shift(1) adicional: al momento de operar un día dado solo puede
    # conocerse el ATR calculado con días ya completados hasta ayer.
    atr_daily_known = atr_daily.shift(1)
    atr_daily_known.index = atr_daily_known.index.normalize()

    hourly_dates = df.index.normalize()
    atr_hourly = atr_daily_known.reindex(hourly_dates)
    atr_hourly.index = df.index
    atr_hourly = atr_hourly.ffill()
    return atr_hourly


def indicators(df, desplaz_mult, atr_len, hold_bars, recup_frac, ventana_horas):
    r_ffill = _session_R(df, ventana_horas)
    atr_hourly = _daily_atr_hourly(df, atr_len)
    threshold = -desplaz_mult * atr_hourly
    entry_hour = (_SESSION_END_HOUR + 1) % 24
    out = pd.DataFrame(
        {
            "R": r_ffill,
            "atr": atr_hourly,
            "threshold": threshold,
            "is_entry_hour": (df.index.hour == entry_hour).astype(float),
            "recup_frac_level": np.full(len(df), recup_frac, dtype=float),
            "hold_bars_level": np.full(len(df), float(hold_bars), dtype=float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, desplaz_mult, atr_len, hold_bars, recup_frac, ventana_horas):
    ind = indicators(df, desplaz_mult, atr_len, hold_bars, recup_frac, ventana_horas)

    entry_hour = (_SESSION_END_HOUR + 1) % 24
    raw_entry = (df.index.hour == entry_hour) & (ind["R"] < ind["threshold"])

    # Desplazamos una barra adicional para garantizar que la decisión se
    # toma exclusivamente con información de barras ya completadas.
    entry_candidate = raw_entry.shift(1).fillna(False)
    r_candidate = ind["R"].shift(1)

    n = len(df)
    close_arr = df["close"].to_numpy()
    entry_candidate_arr = entry_candidate.to_numpy()
    r_candidate_arr = r_candidate.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    entry_price = 0.0
    entry_R = 0.0

    for i in range(n):
        if not in_pos:
            if entry_candidate_arr[i] and not np.isnan(r_candidate_arr[i]):
                in_pos = True
                entry_idx = i
                entry_price = close_arr[i]
                entry_R = r_candidate_arr[i]
                entries[i] = True
            continue

        bars_held = i - entry_idx
        recovered = (close_arr[i] - entry_price) >= (recup_frac * abs(entry_R))
        time_exit = bars_held >= hold_bars

        if recovered or time_exit:
            exits[i] = True
            in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits