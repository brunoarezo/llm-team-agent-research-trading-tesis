import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (50, 300, "int"),      # SMA larga que define la tendencia (4h)
    "rsi_n": (2, 14, "int"),          # periodo del RSI corto de pullback
    "rsi_buy": (10.0, 40.0, "float"), # umbral de sobreventa para comprar el retroceso
    "rsi_sell": (50.0, 85.0, "float"),# umbral de recuperación de momentum para salir
    "stop_pct": (0.01, 0.12, "float"),# % bajo la SMA larga para stop de protección
}

# Duración máxima interna de un pullback (no es un parámetro libre porque no
# escala la posición ni cambia la naturaleza de la señal, solo acota el
# tiempo de espera de la recompra sistemática descrita en la tesis).
_HOLD_MAX_BARS = 40


def _rsi(close, n):
    """RSI causal (suavizado de Wilder vía EWM), sin usar datos futuros."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))

    rsi = rsi.where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    rsi[avg_gain.isna() | avg_loss.isna()] = np.nan
    return rsi


def indicators(df, ma_long, rsi_n, rsi_buy, rsi_sell, stop_pct):
    close = df["close"]

    sma_long = close.rolling(window=ma_long, min_periods=ma_long).mean()
    rsi = _rsi(close, rsi_n)
    stop_level = sma_long * (1.0 - stop_pct)
    trend_up = (close > sma_long).astype(float)

    out = pd.DataFrame(
        {
            "sma_long": sma_long,
            "rsi": rsi,
            "stop_level": stop_level,
            "trend_up": trend_up,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, rsi_n, rsi_buy, rsi_sell, stop_pct):
    ind = indicators(df, ma_long, rsi_n, rsi_buy, rsi_sell, stop_pct)
    close = df["close"]
    sma_long = ind["sma_long"]
    rsi = ind["rsi"]
    stop_level = ind["stop_level"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    sma_vals = sma_long.values
    rsi_vals = rsi.values
    stop_vals = stop_level.values

    for i in range(n):
        if np.isnan(sma_vals[i]) or np.isnan(rsi_vals[i]):
            continue

        if not in_position:
            trend_ok = close_vals[i] > sma_vals[i]
            oversold = rsi_vals[i] < rsi_buy
            if trend_ok and oversold:
                entries.iat[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            rsi_recovered = rsi_vals[i] > rsi_sell
            stop_hit = close_vals[i] < stop_vals[i]
            time_up = bars_in_position >= _HOLD_MAX_BARS

            if rsi_recovered or stop_hit or time_up:
                exits.iat[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits