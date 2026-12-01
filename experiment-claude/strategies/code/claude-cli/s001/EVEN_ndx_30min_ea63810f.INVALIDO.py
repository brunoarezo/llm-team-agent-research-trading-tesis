import pandas as pd

PARAM_SPACE = {
    "k": (0.1, 1.5, "float"),
    "N": (20, 120, "int"),
    "N_trend": (50, 400, "int"),
    "k_stop": (0.3, 3.0, "float"),
    "atr_period": (10, 40, "int"),
}

_CASH_OPEN_TIME = pd.Timestamp("09:30").time()
_CASH_CLOSE_TIME = pd.Timestamp("15:30").time()  # barra 15:30-16:00, última de la sesión de contado


def _session_flags(df):
    idx = df.index
    if getattr(idx, "tz", None) is not None:
        local_idx = idx.tz_convert("America/New_York")
    else:
        local_idx = idx
    times = local_idx.time
    is_cash_open = pd.Series(times == _CASH_OPEN_TIME, index=df.index)
    is_cash_close = pd.Series(times == _CASH_CLOSE_TIME, index=df.index)
    return is_cash_open, is_cash_close


def indicators(df, k, N, N_trend, k_stop, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    is_cash_open, is_cash_close = _session_flags(df)

    # último cierre conocido de la sesión de contado, propagado solo hacia adelante
    last_cash_close = close.where(is_cash_close).ffill()

    # retorno nocturno definido en toda la serie; solo es interpretable en las
    # barras que abren la sesión de contado (se filtra en generate_signals)
    overnight_return = open_ / last_cash_close - 1.0

    # serie de retornos nocturnos evaluada SOLO en las aperturas de contado,
    # para que la desviación típica se calcule en unidades de "sesiones" y no
    # de barras de 30min
    overnight_at_open = overnight_return.where(is_cash_open).dropna()
    min_p = max(5, N // 3)
    # se excluye la sesión actual del cálculo de su propio umbral (shift(1) causal)
    std_at_open = overnight_at_open.rolling(window=N, min_periods=min_p).std().shift(1)
    overnight_std = std_at_open.reindex(df.index).ffill()

    sma_trend = close.rolling(window=N_trend, min_periods=max(2, N_trend // 2)).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=max(3, atr_period // 3)).mean()

    out = pd.DataFrame(index=df.index)
    out["overnight_return"] = overnight_return
    out["overnight_std"] = overnight_std
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    out["is_cash_open"] = is_cash_open.astype(float)
    out["is_cash_close"] = is_cash_close.astype(float)
    return out


def generate_signals(df, k, N, N_trend, k_stop, atr_period):
    ind = indicators(df, k, N, N_trend, k_stop, atr_period)
    close = df["close"]

    is_cash_open = ind["is_cash_open"] > 0.5
    is_cash_close = ind["is_cash_close"] > 0.5

    overnight_return = ind["overnight_return"]
    overnight_std = ind["overnight_std"]
    sma_trend = ind["sma_trend"]
    atr = ind["atr"]

    negative_gap = overnight_return < 0
    magnitude_ok = overnight_return.abs() > (k * overnight_std)
    trend_ok = close > sma_trend

    entries = (is_cash_open & negative_gap & magnitude_ok & trend_ok).fillna(False)

    # nivel de stop fijado en la barra de entrada y mantenido mientras dura la posición
    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()
    stop_level = entry_price - k_stop * entry_atr

    stop_hit = (close < stop_level).fillna(False)

    exits = (is_cash_close | stop_hit) & (~entries)
    exits = exits.fillna(False)

    return entries, exits