import pandas as pd
import numpy as np

# Duración fija (en barras de 1h) de la sesión asiática de Tokio que se usa
# para medir el desplazamiento previo a la entrada. No es un parámetro libre:
# fija la ventana de referencia, no cambia el comportamiento de la estrategia
# más allá de qué barras se agregan.
ASIAN_SESSION_BARS = 9

# Hora (UTC) de cierre de la sesión americana usada para el cierre forzoso
# de la posición al final del día de la entrada. Regla de gestión de riesgo
# fija, no forma parte de la tesis que se optimiza.
AMERICAN_CLOSE_HOUR = 21


PARAM_SPACE = {
    "asian_close_hour": (3, 11, "int"),
    "k_desp": (0.3, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "mult_vol": (1.0, 4.0, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, asian_close_hour, k_desp, n_atr, mult_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR medio de n_atr barras, calculado únicamente con barras ya cerradas
    # antes de la barra actual (shift(1) tras el rolling).
    atr_n = true_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    # Mediana de referencia de 500 barras del propio ATR (ya desplazado, por
    # lo que no incorpora información futura).
    median_atr_500 = atr_n.rolling(500, min_periods=50).median()

    # Nivel de cierre justo antes de que abriera la sesión asiática que
    # acaba de terminar, y cierre con el que esa sesión terminó.
    close_before_session = close.shift(1 + ASIAN_SESSION_BARS)
    close_session_end = close.shift(1)

    session_return = close_session_end / close_before_session - 1.0
    atr_pct = atr_n / close_before_session

    hour = pd.Series(df.index.hour, index=df.index)
    entry_hour_mask = (hour == asian_close_hour).astype(float)

    regime_ok = (atr_n <= mult_vol * median_atr_500).astype(float)

    anomaly_score = (-session_return) / atr_pct.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr_n"] = atr_n
    out["median_atr_500"] = median_atr_500
    out["session_return"] = session_return
    out["atr_pct"] = atr_pct
    out["anomaly_score"] = anomaly_score
    out["threshold"] = k_desp
    out["entry_hour_mask"] = entry_hour_mask
    out["regime_ok"] = regime_ok
    out["recovery_level"] = close_before_session
    out["hold_bars_horizon"] = float(hold_bars)

    return out


def generate_signals(df, asian_close_hour, k_desp, n_atr, mult_vol, hold_bars):
    ind = indicators(df, asian_close_hour, k_desp, n_atr, mult_vol, hold_bars)

    raw_entries = (
        (ind["entry_hour_mask"] > 0.5)
        & (ind["session_return"] < 0.0)
        & (ind["session_return"].abs() > (k_desp * ind["atr_pct"]))
        & (ind["regime_ok"] > 0.5)
    )
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    hours = df.index.hour.to_numpy()
    dates = df.index.date
    recovery_level = ind["recovery_level"].to_numpy()
    raw_entries_arr = raw_entries.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_date = None

    for i in range(n):
        if not in_position and raw_entries_arr[i]:
            in_position = True
            entry_i = i
            entry_date = dates[i]
            entries[i] = True
            continue

        if in_position and i > entry_i:
            cond_time = (i - entry_i) >= hold_bars
            rec_level = recovery_level[entry_i]
            cond_recovery = (not np.isnan(rec_level)) and (close[i] >= rec_level)
            cond_forced = (dates[i] != entry_date) or (hours[i] >= AMERICAN_CLOSE_HOUR)

            if cond_time or cond_recovery or cond_forced:
                exits[i] = True
                in_position = False
                entry_i = -1
                entry_date = None

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s