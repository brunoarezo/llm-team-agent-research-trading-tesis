import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_down": (0.1, 1.5, "float"),
    "vol_n": (10, 60, "int"),
    "ma_trend": (50, 300, "int"),
    "hold_bars": (2, 15, "int"),
    "trend_buffer": (-0.03, 0.05, "float"),
}


def _session_close_mask(idx):
    # Marca la barra que cierra cada sesión de cash, usando solo la fecha
    # (metadato de calendario, conocido de antemano, no un precio futuro).
    date_vals = idx.normalize().values
    n = len(date_vals)
    is_last = np.zeros(n, dtype=bool)
    if n > 0:
        is_last[:-1] = date_vals[:-1] != date_vals[1:]
        is_last[-1] = True
    return is_last, date_vals


def indicators(df, k_down, vol_n, ma_trend, hold_bars, trend_buffer):
    close = df["close"]
    low = df["low"]
    idx = df.index

    is_last_of_day, date_vals = _session_close_mask(idx)
    is_session_close = pd.Series(is_last_of_day, index=idx).astype(float)

    # Mínimo intradía "en formación" (expanding dentro del día, sin mirar
    # barras futuras de la misma sesión); en la barra de cierre coincide
    # con el mínimo completo de la sesión.
    day_group = pd.Series(date_vals, index=idx)
    session_low_running = low.groupby(day_group).cummin()

    # Retorno de sesión, definido solo en la barra de cierre de cada sesión.
    session_close_price = close.where(is_last_of_day)
    prev_session_close = session_close_price.ffill().shift(1)
    session_return_raw = close / prev_session_close - 1.0
    session_return = session_return_raw.where(is_last_of_day)

    # Volatilidad calculada con las `vol_n` sesiones ANTERIORES (excluye la
    # sesión actual), evitando que el propio shock infle su propio umbral.
    sr_only = session_return.dropna()
    sigma_only = sr_only.shift(1).rolling(vol_n, min_periods=vol_n).std()
    session_sigma = sigma_only.reindex(idx)

    drop_threshold = -k_down * session_sigma

    sma_trend = close.rolling(ma_trend, min_periods=ma_trend).mean()
    trend_level = sma_trend * (1.0 + trend_buffer)

    out = pd.DataFrame(index=idx)
    out["is_session_close"] = is_session_close
    out["session_return"] = session_return
    out["session_sigma"] = session_sigma
    out["drop_threshold"] = drop_threshold
    out["sma_trend"] = sma_trend
    out["trend_level"] = trend_level
    out["session_low_running"] = session_low_running
    return out


def generate_signals(df, k_down, vol_n, ma_trend, hold_bars, trend_buffer):
    ind = indicators(df, k_down, vol_n, ma_trend, hold_bars, trend_buffer)
    idx = df.index
    n = len(df)

    is_session_close = ind["is_session_close"] > 0.5
    cond_drop = ind["session_return"] < ind["drop_threshold"]
    cond_trend = df["close"] > ind["trend_level"]

    entries = (is_session_close & cond_drop & cond_trend).fillna(False)

    exits = pd.Series(False, index=idx)

    # Salida por tenencia fija de `hold_bars` barras tras cada entrada.
    entry_positions = np.flatnonzero(entries.to_numpy())
    for i in entry_positions:
        exit_i = min(i + hold_bars, n - 1)
        exits.iloc[exit_i] = True

    # Salida anticipada: el cierre perfora el mínimo de la sesión que
    # generó la señal (nivel ya conocido antes de entrar).
    trigger_low = ind["session_low_running"].where(entries).ffill()
    broke_low = (df["close"] < trigger_low).fillna(False)
    exits = exits | broke_low

    return entries, exits