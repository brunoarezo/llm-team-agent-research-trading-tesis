import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (50, 250, "int"),
    "pull_n": (3, 12, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "exit_n": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()


def indicators(df, trend_n, pull_n, atr_n, k_atr, exit_n):
    close = df["close"]
    high = df["high"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_exit = close.rolling(exit_n, min_periods=exit_n).mean()
    atr = _atr(df, atr_n)

    # Máximo de high dentro de la ventana de retroceso, incluyendo la barra actual,
    # sin usar información futura (rolling estándar, no centrado).
    rolling_high = high.rolling(pull_n, min_periods=pull_n).max()

    pullback = rolling_high - close
    pullback_atr = pullback / atr

    uptrend = close > sma_trend
    deep_pullback = pullback > (k_atr * atr)
    bullish_bar = close > df["open"]

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "sma_exit": sma_exit,
            "atr": atr,
            "rolling_high": rolling_high,
            "pullback": pullback,
            "pullback_atr": pullback_atr,
            "uptrend": uptrend.astype(float),
            "deep_pullback": deep_pullback.astype(float),
            "bullish_bar": bullish_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_n, pull_n, atr_n, k_atr, exit_n):
    ind = indicators(df, trend_n, pull_n, atr_n, k_atr, exit_n)

    close = df["close"]

    uptrend = ind["uptrend"] > 0.5
    deep_pullback = ind["deep_pullback"] > 0.5
    bullish_bar = ind["bullish_bar"] > 0.5

    valid = ind["sma_trend"].notna() & ind["atr"].notna() & ind["rolling_high"].notna()

    entries = uptrend & deep_pullback & bullish_bar & valid
    entries = entries.fillna(False)

    exit_signal = (close > ind["sma_exit"]) & ind["sma_exit"].notna()
    exit_signal = exit_signal.fillna(False)

    # Salida temporal (hold_max barras) implementada de forma vectorizada:
    # se combina con la salida por reversión a la media corta dentro de un
    # bucle de estado simple, ya que depende de la posición abierta.
    hold_max = max(exit_n, pull_n, atr_n)  # límite de barras en posición ligado a exit_n

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entries_arr = entries.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()

    in_position = False
    bars_in_trade = 0
    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_signal_arr[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0

    return entries, exits