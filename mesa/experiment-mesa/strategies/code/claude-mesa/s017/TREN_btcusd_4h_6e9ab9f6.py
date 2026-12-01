import pandas as pd
import numpy as np

PARAM_SPACE = {
    "buf": (0.02, 1.2, "float"),
    "k_trail": (0.5, 8.0, "float"),
    "n_atr": (10, 150, "int"),
}

CYCLE_BARS = 30  # tope de ciclo constante (5 dias de 4h), no optimizable


def indicators(df, buf, k_trail, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # Barras operables: excluye SIEMPRE el cierre de las 00:00 del broker.
    operable = pd.Series(df.index.hour != 0, index=df.index)

    # Maximo de la semana de broker ANTERIOR, ya cerrada (nivel exogeno de calendario).
    iso = df.index.isocalendar()
    week_id = (iso["year"].astype(int) * 100 + iso["week"].astype(int))
    week_id = pd.Series(week_id.values, index=df.index)

    weekly_high = high.groupby(week_id).max()
    weekly_high_prev_week = weekly_high.shift(1)  # valor de la semana anterior, ya cerrada
    wh_prev = week_id.map(weekly_high_prev_week)
    wh_prev = pd.Series(wh_prev.values, index=df.index)

    breakout_level = wh_prev + buf * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["wh_prev"] = wh_prev
    out["breakout_level"] = breakout_level
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, buf, k_trail, n_atr):
    ind = indicators(df, buf, k_trail, n_atr)

    close_vals = df["close"].values
    atr_vals = ind["atr"].values
    wh_prev_vals = ind["wh_prev"].values
    breakout_vals = ind["breakout_level"].values
    operable_vals = ind["operable"].values.astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_atr = np.nan
    highest_close = -np.inf
    bars_in_trade = 0

    for i in range(n):
        if not operable_vals[i]:
            # La barra de las 00:00 nunca se opera, ni para entrar ni para salir;
            # la decision se difiere al cierre de la barra de las 04:00.
            continue

        if in_position:
            bars_in_trade += 1
            if close_vals[i] > highest_close:
                highest_close = close_vals[i]

            # ATR congelado en el valor de la barra de entrada.
            trail_stop = highest_close - k_trail * entry_atr
            cycle_done = bars_in_trade >= CYCLE_BARS

            if close_vals[i] < trail_stop or cycle_done:
                exits.iat[i] = True
                in_position = False
                entry_atr = np.nan
                highest_close = -np.inf
                bars_in_trade = 0
        else:
            level = breakout_vals[i]
            atr_i = atr_vals[i]
            wh_i = wh_prev_vals[i]
            if not (np.isnan(level) or np.isnan(atr_i) or np.isnan(wh_i)):
                if close_vals[i] > level:
                    entries.iat[i] = True
                    in_position = True
                    entry_atr = atr_i
                    highest_close = close_vals[i]
                    bars_in_trade = 0

    return entries, exits