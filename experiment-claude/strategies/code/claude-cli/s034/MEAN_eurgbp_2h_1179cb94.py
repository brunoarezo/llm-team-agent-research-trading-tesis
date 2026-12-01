import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "pct_threshold": (5.0, 25.0, "float"),
    "lookback_hist": (200, 800, "int"),
    "hold_bars": (10, 40, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def indicators(df, n, pct_threshold, lookback_hist, hold_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las últimas n barras (usa solo datos pasados/actuales).
    cumret = close.pct_change(n)

    q = pct_threshold / 100.0
    min_p = max(int(lookback_hist * 0.5), n + 1)

    # Percentil bajo y mediana histórica del retorno acumulado, calculados
    # sobre una ventana móvil trailing (nunca usa datos futuros).
    roll_quantile = cumret.rolling(lookback_hist, min_periods=min_p).quantile(q)
    roll_median = cumret.rolling(lookback_hist, min_periods=min_p).median()

    # ATR de 24 barras (True Range clásico, ventana fija según la idea).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    out = pd.DataFrame(
        {
            "cumret": cumret,
            "roll_quantile": roll_quantile,
            "roll_median": roll_median,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, pct_threshold, lookback_hist, hold_bars, atr_mult):
    ind = indicators(df, n, pct_threshold, lookback_hist, hold_bars, atr_mult)
    close = df["close"]
    open_ = df["open"]

    cumret = ind["cumret"]
    roll_quantile = ind["roll_quantile"]
    roll_median = ind["roll_median"]
    atr = ind["atr"]

    # Primer signo de estabilización tras una caída extrema y estadísticamente
    # rara (por debajo del percentil p de la propia distribución histórica).
    entry_condition = (
        (cumret < 0)
        & (cumret < roll_quantile)
        & (close > open_)
        & atr.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    cumret_vals = cumret.to_numpy()
    roll_median_vals = roll_median.to_numpy()
    atr_vals = atr.to_numpy()
    close_vals = close.to_numpy()
    entry_cond_vals = entry_condition.to_numpy()

    for i in range(len(df)):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            exit_signal = False

            # Reversión completa: el retorno acumulado vuelve sobre su mediana histórica.
            if not np.isnan(roll_median_vals[i]) and not np.isnan(cumret_vals[i]):
                if cumret_vals[i] > roll_median_vals[i]:
                    exit_signal = True

            # Salida por tiempo máximo en posición.
            if bars_held >= hold_bars:
                exit_signal = True

            # Stop de protección fijado en la entrada según el ATR de ese momento.
            if not np.isnan(entry_atr):
                stop_level = entry_price - atr_mult * entry_atr
                if close_vals[i] <= stop_level:
                    exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    return entries, exits