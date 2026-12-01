import pandas as pd
import numpy as np

# Barras máximas en posición (regla de seguridad "hold_max" de la idea).
# Se fija como constante interna, no como parámetro libre, para no superar
# el límite de 5 parámetros optimizables.
_HOLD_MAX_BARS = 60


PARAM_SPACE = {
    "fast_n": (10, 40, "int"),        # SMA de régimen (retroceso intermedio)
    "slow_n": (60, 200, "int"),       # SMA estructural (tendencia de fondo)
    "rsi_n": (7, 21, "int"),          # periodo del RSI
    "rsi_buy": (25.0, 50.0, "float"), # RSI máximo para permitir la entrada
    "rsi_exit": (50.0, 75.0, "float"),# RSI mínimo que fuerza la salida
}


def _rsi(close, rsi_n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.rolling(window=rsi_n, min_periods=rsi_n).mean()
    avg_loss = loss.rolling(window=rsi_n, min_periods=rsi_n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Cuando no hubo pérdidas en la ventana (avg_loss == 0) el RSI es 100.
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, fast_n, slow_n, rsi_n, rsi_buy, rsi_exit):
    close = df["close"]

    sma_fast = close.rolling(window=fast_n, min_periods=fast_n).mean()
    sma_slow = close.rolling(window=slow_n, min_periods=slow_n).mean()
    rsi = _rsi(close, rsi_n)

    trend_ok = close > sma_slow
    dist_fast = close - sma_fast
    dist_slow = close - sma_slow

    out = pd.DataFrame(index=df.index)
    out["sma_fast"] = sma_fast
    out["sma_slow"] = sma_slow
    out["rsi"] = rsi
    out["trend_ok"] = trend_ok.astype(float)
    out["dist_fast"] = dist_fast
    out["dist_slow"] = dist_slow
    return out


def generate_signals(df, fast_n, slow_n, rsi_n, rsi_buy, rsi_exit):
    close = df["close"]
    ind = indicators(df, fast_n, slow_n, rsi_n, rsi_buy, rsi_exit)

    sma_fast = ind["sma_fast"]
    rsi = ind["rsi"]
    trend_ok = ind["trend_ok"] > 0.5

    # Cruce a la baja de la SMA de régimen: en la barra previa el cierre
    # estaba por encima (o igual) y en la barra actual queda por debajo.
    prev_above = close.shift(1) >= sma_fast.shift(1)
    now_below = close < sma_fast
    cross_down = prev_above & now_below

    entries = trend_ok & cross_down & (rsi < rsi_buy)
    entries = entries.fillna(False)

    # Salida: recuperación de la SMA de régimen con barra completa por
    # encima, o sobrecompra de corto plazo (RSI alto), o límite de barras
    # en posición desde la entrada (causal: solo usa entradas pasadas).
    exit_recover = close > sma_fast
    exit_rsi = rsi > rsi_exit
    exit_hold = entries.shift(_HOLD_MAX_BARS, fill_value=False)

    exits = exit_recover | exit_rsi | exit_hold
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits