import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (30, 150, "int"),
    "trend_n": (100, 300, "int"),
    "exit_n": (10, 60, "int"),
}


def indicators(df, entry_n, trend_n, exit_n):
    close = df["close"]

    # Máximo de las entry_n barras anteriores, excluyendo la actual
    breakout_high = close.shift(1).rolling(entry_n).max()

    # Media de tendencia sobre barras cerradas
    trend_sma = close.rolling(trend_n).mean()

    # Máximo móvil de exit_n barras (incluye la barra actual, que ya está cerrada)
    rolling_high_exit = close.rolling(exit_n).max()

    # Marca si la barra actual es un nuevo máximo de exit_n barras
    is_new_high = (close >= rolling_high_exit).astype(int)

    # Número de barras transcurridas desde el último nuevo máximo de exit_n barras
    # (cuenta consecutiva de barras sin renovar máximo)
    def bars_since_last_high(flags):
        out = np.empty(len(flags))
        out[:] = np.nan
        counter = np.nan
        for i, v in enumerate(flags):
            if np.isnan(v):
                out[i] = np.nan
                continue
            if v == 1:
                counter = 0
            else:
                counter = counter + 1 if not np.isnan(counter) else np.nan
            out[i] = counter
        return out

    bars_since_high = pd.Series(
        bars_since_last_high(is_new_high.where(rolling_high_exit.notna()).values),
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["breakout_high"] = breakout_high
    out["trend_sma"] = trend_sma
    out["rolling_high_exit"] = rolling_high_exit
    out["is_new_high"] = is_new_high
    out["bars_since_high"] = bars_since_high
    return out


def generate_signals(df, entry_n, trend_n, exit_n):
    close = df["close"]
    ind = indicators(df, entry_n, trend_n, exit_n)

    entries = (close > ind["breakout_high"]) & (close > ind["trend_sma"])
    entries = entries.fillna(False)

    stagnation = ind["bars_since_high"] >= exit_n
    trend_broken = close < ind["trend_sma"]

    exits = (stagnation.fillna(False)) | (trend_broken.fillna(False))

    return entries, exits