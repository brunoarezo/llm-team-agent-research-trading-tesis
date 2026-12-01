import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (50, 250, "int"),
    "n_max": (5, 40, "int"),
    "pull_min": (0.2, 3.0, "float"),
    "pull_max": (2.0, 10.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_largo, n_max, pull_min, pull_max, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo, min_periods=n_largo).mean()

    # Máximo de cierres de las últimas n_max barras, SIN incluir la barra
    # actual como parte del propio máximo posterior: usamos rolling normal
    # (incluye la barra actual, que ya está cerrada, no hay fuga de futuro).
    roll_max_close = close.rolling(n_max, min_periods=n_max).max()

    # Retroceso porcentual respecto al máximo reciente (positivo = por debajo)
    pullback_pct = (roll_max_close - close) / roll_max_close * 100.0

    close_prev = close.shift(1)
    momentum_up = close - close_prev

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["roll_max_close"] = roll_max_close
    out["pullback_pct"] = pullback_pct
    out["momentum_up"] = momentum_up
    return out


def generate_signals(df, n_largo, n_max, pull_min, pull_max, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_max, pull_min, pull_max, hold_max)

    sma_largo = ind["sma_largo"]
    roll_max_close = ind["roll_max_close"]
    pullback_pct = ind["pullback_pct"]

    regime_up = close > sma_largo
    shallow_pullback = (pullback_pct >= pull_min) & (pullback_pct <= pull_max)
    resumed = close > close.shift(1)

    entries_raw = regime_up & shallow_pullback & resumed
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_threshold = np.nan  # roll_max_close previo a la entrada

    close_vals = close.values
    sma_vals = sma_largo.values
    roll_max_vals = roll_max_close.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                entry_threshold = roll_max_vals[i]
        else:
            bars_in_trade += 1
            sma_now = sma_vals[i]
            close_now = close_vals[i]

            breakout = (not np.isnan(entry_threshold)) and (close_now > entry_threshold)
            below_sma = (not np.isnan(sma_now)) and (close_now < sma_now)
            time_stop = bars_in_trade >= hold_max

            if breakout or below_sma or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_threshold = np.nan
                bars_in_trade = 0

    return entries, exits