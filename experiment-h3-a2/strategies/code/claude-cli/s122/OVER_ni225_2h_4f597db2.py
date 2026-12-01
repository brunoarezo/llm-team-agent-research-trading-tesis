import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (9, 19, "int"),
    "lookback": (10, 80, "int"),
    "pct_max": (0.2, 0.8, "float"),
    "hold_bars": (1, 8, "int"),
    "tp_atr": (0.3, 3.0, "float"),
}


def indicators(df, close_hour, lookback, pct_max, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Barra que coincide con el cierre de la sesión de contado de Tokio
    # (definida por la hora local del índice horario de la barra).
    is_close_bar = (df.index.hour == close_hour)

    # Serie de cierres SOLO en las barras de cierre de Tokio, en orden
    # cronológico. El percentil se calcula sobre estas "barras diarias
    # equivalentes", nunca sobre barras intermedias.
    session_closes = close[is_close_bar]
    thresh_at_close = session_closes.rolling(
        window=lookback, min_periods=lookback
    ).quantile(pct_max)

    # Se reindexa al índice completo y se propaga hacia adelante: en la
    # propia barra de cierre el valor ya está disponible (no hay shift),
    # y en las barras intermedias se arrastra el último umbral conocido
    # (operación causal, sin usar información futura).
    threshold = thresh_at_close.reindex(df.index).ffill()

    # ATR causal (Wilder simplificado) sobre `atr_n` barras fijas.
    atr_n = 14
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    target_gain = tp_atr * atr

    out = pd.DataFrame(index=df.index)
    out["is_close_bar"] = is_close_bar.astype(int)
    out["session_close"] = close.where(is_close_bar)
    out["threshold"] = threshold
    out["dist_to_threshold"] = close - threshold
    out["atr"] = atr
    out["target_gain"] = target_gain
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, close_hour, lookback, pct_max, hold_bars, tp_atr):
    ind = indicators(df, close_hour, lookback, pct_max, hold_bars, tp_atr)

    close_bar = ind["is_close_bar"].astype(bool)
    threshold = ind["threshold"]

    entries = close_bar & threshold.notna() & (df["close"] < threshold)

    n = len(df)
    close_vals = df["close"].to_numpy()
    target_gain_vals = ind["target_gain"].to_numpy()

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        entry_price = close_vals[i]
        target_gain = target_gain_vals[i]
        max_j = min(i + hold_bars, n - 1)
        exit_pos = max_j

        if not np.isnan(target_gain):
            for j in range(i + 1, max_j + 1):
                if (close_vals[j] - entry_price) >= target_gain:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits