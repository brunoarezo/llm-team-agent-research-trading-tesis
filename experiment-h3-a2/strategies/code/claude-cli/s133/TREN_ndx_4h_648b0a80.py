import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 80, "int"),      # ventana de la SMA que define el régimen alcista
    "rsi_n": (5, 30, "int"),         # periodo del RSI usado para detectar el retroceso
    "rsi_buy": (35.0, 60.0, "float"),  # nivel de RSI cuyo cruce al alza marca fin de retroceso
    "max_hold": (5, 40, "int"),      # barras máximas en posición antes de salir por tiempo
}


def _rsi(close, rsi_n):
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    avg_up = up.ewm(alpha=1.0 / rsi_n, min_periods=rsi_n, adjust=False).mean()
    avg_down = down.ewm(alpha=1.0 / rsi_n, min_periods=rsi_n, adjust=False).mean()
    rs = avg_up / avg_down  # avg_down=0 y avg_up>0 -> rs=inf -> rsi=100 (correcto, sin lookahead)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def indicators(df, trend_n, rsi_n, rsi_buy, max_hold):
    close = df["close"]

    lb = max(1, trend_n // 4)  # ventana corta derivada de trend_n (pendiente y ruptura)

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_trend_prev = sma_trend.shift(lb)

    rsi = _rsi(close, rsi_n)

    # Máximo de las 'lb' barras previas a la actual (no incluye la barra en curso: sin lookahead)
    recent_high = close.shift(1).rolling(lb, min_periods=lb).max()

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_trend_prev": sma_trend_prev,
            "rsi": rsi,
            "recent_high": recent_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, rsi_n, rsi_buy, max_hold):
    ind = indicators(df, trend_n, rsi_n, rsi_buy, max_hold)
    close = df["close"]

    sma_trend = ind["sma_trend"]
    sma_trend_prev = ind["sma_trend_prev"]
    rsi = ind["rsi"]
    recent_high = ind["recent_high"]

    # Régimen alcista: precio por encima de la SMA larga y SMA larga en ascenso
    regime_up = (close > sma_trend) & (sma_trend > sma_trend_prev)

    # Retroceso resuelto: RSI cruza al alza rsi_buy (estaba por debajo en la barra previa)
    rsi_prev = rsi.shift(1)
    cross_up = (rsi_prev < rsi_buy) & (rsi >= rsi_buy)

    entries = (regime_up & cross_up).fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    sma_vals = sma_trend.to_numpy()
    recent_high_vals = recent_high.to_numpy()
    entries_vals = entries.to_numpy()

    regime_invalid = np.where(np.isnan(sma_vals), False, close_vals < sma_vals)
    breakout_exit = np.where(
        np.isnan(recent_high_vals), False, close_vals > recent_high_vals
    )

    exits_vals = np.zeros(n, dtype=bool)
    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if breakout_exit[i] or regime_invalid[i] or bars_held >= max_hold:
                exits_vals[i] = True
                in_position = False
                bars_held = 0
        elif entries_vals[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits