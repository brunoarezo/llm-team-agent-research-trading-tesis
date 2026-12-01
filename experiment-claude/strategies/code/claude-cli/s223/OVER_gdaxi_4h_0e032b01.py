import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 80, "int"),          # SMA lenta de tendencia sobre el cierre
    "vol_n": (5, 50, "int"),           # ventana para la volatilidad realizada
    "vol_pct": (0.3, 0.9, "float"),    # percentil de referencia sobre 250 barras
    "bars_per_session": (1, 4, "int"), # nº de barras de 4h que forman una sesión europea
    "hold_bars": (1, 4, "int"),        # barras que se mantiene la posición (salida = shift positivo)
}


def _session_structure(df, bars_per_session):
    """Devuelve, de forma causal, el índice de barra dentro del día y el flag
    de 'última barra de la sesión'. Usa únicamente la marca temporal de la
    propia barra y un conteo acumulado desde el inicio del día (cumcount),
    que solo depende de la barra actual y de las anteriores del mismo día,
    nunca de barras futuras."""
    day = pd.DatetimeIndex(df.index).normalize()
    bars_since_open = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_open = pd.Series(day, index=df.index).groupby(day).cumcount()
    bars_since_open = pd.Series(bars_since_open.values, index=df.index)
    is_session_last = (bars_since_open == (bars_per_session - 1))
    return bars_since_open, is_session_last


def indicators(df, sma_n, vol_n, vol_pct, bars_per_session, hold_bars):
    close = df["close"]

    # Tendencia lenta: SMA sobre cierres ya cerrados (ventana hacia atrás).
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # Volatilidad realizada sobre retornos logarítmicos, ventana hacia atrás.
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    # Percentil vol_pct de la volatilidad dentro de las últimas 250 barras
    # (incluida la actual), calculado con una ventana rolling causal.
    vol_threshold = realized_vol.rolling(window=250, min_periods=250).quantile(vol_pct)

    # Estructura de sesión: qué barra dentro del día es, y si es la última
    # (última barra de 4h que cierra la sesión europea), calculada solo con
    # información pasada/actual (cumcount dentro del día).
    bars_since_open, is_session_last = _session_structure(df, bars_per_session)

    trend_ok = close > sma
    vol_ok = realized_vol < vol_threshold

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["bars_since_open"] = bars_since_open.astype(float)
    out["is_session_last"] = is_session_last.astype(float)
    out["trend_ok"] = trend_ok.astype(float)
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df, sma_n, vol_n, vol_pct, bars_per_session, hold_bars):
    ind = indicators(df, sma_n, vol_n, vol_pct, bars_per_session, hold_bars)

    condition = (
        ind["trend_ok"].astype(bool)
        & ind["vol_ok"].astype(bool)
        & ind["is_session_last"].astype(bool)
    )
    entries = condition.fillna(False).astype(bool)

    # Salida determinista: se mantiene exactamente hold_bars barras. Al ser
    # un desplazamiento POSITIVO, la señal de salida en la barra t solo usa
    # la señal de entrada de una barra pasada (t - hold_bars); no se mira
    # nada por delante. Con hold_bars=1 y bars_per_session correcto, la
    # salida cae en el cierre de la primera barra de 4h de la sesión
    # siguiente, tal como pide la idea.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits