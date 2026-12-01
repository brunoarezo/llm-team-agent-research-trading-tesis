import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "a": (0.3, 1.5, "float"),          # umbral gz para entrar (gap bajista significativo)
    "a_max": (2.0, 5.0, "float"),      # umbral gz de exclusion (gap extremo = evento real)
    "d_sessions": (10, 40, "int"),     # sesiones para estimar sigma del gap diario
    "m_sessions": (20, 100, "int"),    # sesiones para el filtro de regimen (SMA)
    "stop_sig": (1.0, 4.0, "float"),   # multiplo de ATR para el stop
}


def _daily_maps(df):
    """Agrupa las barras intradia por sesion (fecha calendario) y devuelve
    la clave de dia por barra junto con la posicion de cada barra dentro
    de su sesion. No usa informacion futura: solo agrupa por fecha."""
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    bar_rank = df.groupby(day).cumcount()
    n_per_day = df.groupby(day)["close"].transform("size")
    is_first_bar = bar_rank == 0
    is_last_bar = bar_rank == (n_per_day - 1)
    return day, is_first_bar, is_last_bar


def indicators(df, a, a_max, d_sessions, m_sessions, stop_sig):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    day, is_first_bar, is_last_bar = _daily_maps(df)

    # --- Nivel diario (una observacion por sesion) ---
    daily_close = df.groupby(day)["close"].last()   # cierre de cada sesion (cash)
    daily_first_close = df.groupby(day)["close"].first()  # p_open de cada sesion

    log_daily_close = np.log(daily_close)
    daily_ret = log_daily_close.diff()

    sigma_daily = daily_ret.rolling(d_sessions).std()
    sigma_for_day = sigma_daily.shift(1)  # solo sigma conocida ANTES de que abra la sesion
    sigma_for_day = sigma_for_day.replace(0.0, np.nan)

    sma_daily = daily_close.rolling(m_sessions).mean()
    prev_close_daily = daily_close.shift(1)   # close de la sesion anterior = p_ref
    prev_sma_daily = sma_daily.shift(1)       # SMA_M conocida al cierre de la sesion anterior

    regime_ok_daily = (prev_close_daily > prev_sma_daily).astype(float)

    gap_daily = np.log(daily_first_close) - np.log(prev_close_daily)
    gz_daily = gap_daily / sigma_for_day

    signal_ok_daily = (
        (gz_daily < -a) & (gz_daily > -a_max) & (regime_ok_daily == 1.0)
    ).astype(float)

    # --- Difusion de valores diarios a cada barra intradia de su sesion ---
    def broadcast(daily_series):
        return day.map(daily_series)

    gz = broadcast(gz_daily)
    sigma = broadcast(sigma_for_day)
    regime_ok = broadcast(regime_ok_daily)
    p_ref = broadcast(prev_close_daily)
    p_open = broadcast(daily_first_close)
    signal_ok = broadcast(signal_ok_daily)

    # --- ATR(20) intradia sobre barras de 15min ---
    prev_close_bar = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_bar).abs(),
            (low - prev_close_bar).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(20).mean()

    # ATR conocido al cierre de la primera barra de cada sesion (usado para el stop)
    atr_first_vals = atr[is_first_bar]
    atr_first_daily = pd.Series(atr_first_vals.values, index=day[is_first_bar].values)
    atr_entry = broadcast(atr_first_daily)

    stop_price = p_open - stop_sig * atr_entry

    out = pd.DataFrame(index=df.index)
    out["gz"] = gz
    out["sigma"] = sigma
    out["regime_ok"] = regime_ok
    out["p_ref"] = p_ref
    out["p_open"] = p_open
    out["atr"] = atr
    out["atr_entry"] = atr_entry
    out["stop_price"] = stop_price
    out["signal_ok"] = signal_ok
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, a, a_max, d_sessions, m_sessions, stop_sig):
    ind = indicators(df, a, a_max, d_sessions, m_sessions, stop_sig)
    close = df["close"]

    is_first_bar = ind["is_first_bar"] == 1.0
    is_last_bar = ind["is_last_bar"] == 1.0
    signal_ok = ind["signal_ok"].fillna(0.0) == 1.0

    # La decision se toma con el cierre de la 1a barra (09:00-09:15), conocida
    # al final de esa barra. La entrada real se ejecuta en la barra SIGUIENTE
    # (apertura ~09:15), por eso se desplaza una posicion hacia adelante.
    trigger_at_first_bar = is_first_bar & signal_ok
    entries = trigger_at_first_bar.shift(1, fill_value=False)
    entries = entries.fillna(False).astype(bool)

    target_hit = close >= ind["p_ref"]
    stop_hit = close <= ind["stop_price"]

    exits = (target_hit.fillna(False) | stop_hit.fillna(False) | is_last_bar).astype(bool)

    return entries, exits