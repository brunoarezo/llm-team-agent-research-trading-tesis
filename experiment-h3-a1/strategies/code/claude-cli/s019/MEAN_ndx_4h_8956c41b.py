import pandas as pd

PARAM_SPACE = {
    "n_baja": (2, 6, "int"),        # cierres consecutivos a la baja exigidos
    "n_tend": (20, 150, "int"),     # ventana de la media/desv. de tendencia de fondo
    "max_caida": (1.0, 4.0, "float"),  # múltiplo de desv. típica que acota el retroceso admitido
    "hold_max": (2, 15, "int"),     # barras máximas en posición
}


def indicators(df, n_baja, n_tend, max_caida, hold_max):
    close = df["close"]
    returns = close.pct_change()

    # Racha de cierres consecutivos a la baja (0 cuando el cierre no baja).
    down_bar = (close < close.shift(1)).astype(int)
    reset_grp = (down_bar != down_bar.shift(1)).cumsum()
    down_streak = down_bar.groupby(reset_grp).cumsum()

    # Tendencia de fondo: media móvil de cierre y volatilidad de retornos.
    sma_trend = close.rolling(n_tend, min_periods=n_tend).mean()
    std_ret = returns.rolling(n_tend, min_periods=n_tend).std()

    # Retroceso acumulado desde el máximo de las últimas n_baja+1 barras.
    window = n_baja + 1
    roll_max = close.rolling(window, min_periods=window).max()
    drawdown = (roll_max - close) / roll_max
    drawdown_threshold = max_caida * std_ret

    out = pd.DataFrame(index=df.index)
    out["down_streak"] = down_streak
    out["sma_trend"] = sma_trend
    out["std_ret"] = std_ret
    out["roll_max"] = roll_max
    out["drawdown"] = drawdown
    out["drawdown_threshold"] = drawdown_threshold
    out["uptrend"] = close > sma_trend
    return out


def generate_signals(df, n_baja, n_tend, max_caida, hold_max):
    close = df["close"]
    ind = indicators(df, n_baja, n_tend, max_caida, hold_max)

    setup = (
        (ind["down_streak"] >= n_baja)
        & ind["uptrend"]
        & (ind["drawdown"] < ind["drawdown_threshold"])
    )
    bullish_bar = close > close.shift(1)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    setup_vals = setup.to_numpy()
    bullish_vals = bullish_bar.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(len(df.index)):
        if in_position:
            bars_held += 1
            if bullish_vals[i] or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if setup_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits