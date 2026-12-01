import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "drop_atr": (0.2, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "regime_ma": (20, 100, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n_down, drop_atr, atr_n, regime_ma, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    regime_sma = close.rolling(regime_ma, min_periods=regime_ma).mean()

    is_down = close < prev_close
    down_streak = is_down.astype(int).groupby((~is_down).cumsum()).cumsum().astype(float)

    price_drop_n = close - close.shift(n_down)

    out = pd.DataFrame(
        {
            "atr": atr,
            "regime_sma": regime_sma,
            "down_streak": down_streak,
            "price_drop_n": price_drop_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, drop_atr, atr_n, regime_ma, hold_max):
    ind = indicators(df, n_down, drop_atr, atr_n, regime_ma, hold_max)
    close = df["close"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    down_streak = ind["down_streak"].values
    price_drop_n = ind["price_drop_n"].values
    atr = ind["atr"].values
    regime_sma = ind["regime_sma"].values
    close_v = close.values

    min_bar = max(n_down, atr_n, regime_ma) + 1

    position = False
    bars_held = 0
    entry_ref_price = np.nan

    for i in range(n):
        if i < min_bar:
            continue

        if not position:
            cond_streak = down_streak[i] >= n_down

            cond_mag = (
                not np.isnan(price_drop_n[i])
                and not np.isnan(atr[i])
                and price_drop_n[i] <= -drop_atr * atr[i]
            )

            cond_regime = not np.isnan(regime_sma[i]) and close_v[i] > regime_sma[i]

            if cond_streak and cond_mag and cond_regime:
                entries[i] = True
                position = True
                bars_held = 0
                # close de la barra anterior al inicio del tramo bajista
                entry_ref_price = close_v[i - n_down]
        else:
            bars_held += 1
            if close_v[i] > entry_ref_price or bars_held >= hold_max:
                exits[i] = True
                position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits