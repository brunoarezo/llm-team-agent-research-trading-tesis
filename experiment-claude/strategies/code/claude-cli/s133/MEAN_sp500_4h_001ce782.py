import pandas as pd
import numpy as np


PARAM_SPACE = {
    "ma_long": (100, 300, "int"),
    "ma_short": (5, 30, "int"),
    "rsi_n": (5, 30, "int"),
    "rsi_entry": (15.0, 40.0, "float"),
    "hold_max": (10, 80, "int"),
}

# Nivel de salida por resolución del retroceso: RSI recuperando zona neutral-alta.
# Se fija como constante (no como parámetro libre) para no exceder el máximo de 5.
_RSI_EXIT = 55.0


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.rolling(window=n, min_periods=n).mean()
    avg_loss = loss.rolling(window=n, min_periods=n).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Cuando avg_loss es 0 y avg_gain > 0, la serie sube sin caídas: RSI = 100.
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    # Cuando ambos promedios son 0 (precio plano), RSI neutral = 50.
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def indicators(df, ma_long, ma_short, rsi_n, rsi_entry, hold_max):
    close = df["close"]

    sma_long = close.rolling(window=ma_long, min_periods=ma_long).mean()
    sma_short = close.rolling(window=ma_short, min_periods=ma_short).mean()
    rsi = _rsi(close, rsi_n)

    out = pd.DataFrame(
        {
            "sma_long": sma_long,
            "sma_short": sma_short,
            "rsi": rsi,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, ma_short, rsi_n, rsi_entry, hold_max):
    ind = indicators(df, ma_long, ma_short, rsi_n, rsi_entry, hold_max)

    close = df["close"].to_numpy()
    sma_long = ind["sma_long"].to_numpy()
    sma_short = ind["sma_short"].to_numpy()
    rsi = ind["rsi"].to_numpy()

    n = len(df)

    raw_entry = (
        (close > sma_long)
        & (rsi < rsi_entry)
        & (close < sma_short)
        & ~np.isnan(sma_long)
        & ~np.isnan(sma_short)
        & ~np.isnan(rsi)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1

            cond_rsi_exit = (not np.isnan(rsi[i])) and rsi[i] > _RSI_EXIT
            cond_price_exit = (not np.isnan(sma_short[i])) and close[i] > sma_short[i]
            cond_time_exit = bars_in_trade >= hold_max

            if cond_rsi_exit or cond_price_exit or cond_time_exit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits