import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_n": (5, 80, "int"),
    "breakout_n": (3, 40, "int"),
    "giveback_mult": (0.5, 6.0, "float"),
    "atr_window": (5, 50, "int"),
}


def indicators(df, ema_n, breakout_n, giveback_mult, atr_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_window, min_periods=atr_window).mean()

    ema = close.ewm(span=ema_n, adjust=False).mean()
    ema_slope = ema.diff()

    rolling_close_max = close.rolling(window=breakout_n, min_periods=breakout_n).max()

    out = pd.DataFrame(
        {
            "ema": ema,
            "ema_slope": ema_slope,
            "atr": atr,
            "true_range": true_range,
            "rolling_close_max": rolling_close_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ema_n, breakout_n, giveback_mult, atr_window):
    ind = indicators(df, ema_n, breakout_n, giveback_mult, atr_window)

    close = df["close"]
    high = df["high"]
    ema = ind["ema"]
    ema_slope = ind["ema_slope"]
    atr = ind["atr"]
    rolling_close_max = ind["rolling_close_max"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    mfe_high = np.nan

    for i in range(n):
        c = close.iloc[i]
        h = high.iloc[i]
        e = ema.iloc[i]
        es = ema_slope.iloc[i]
        a = atr.iloc[i]
        rmax = rolling_close_max.iloc[i]

        if in_position:
            # Actualiza el maximo de highs observado desde la entrada (inclusive),
            # usando solo informacion hasta la barra actual.
            if np.isnan(mfe_high) or h > mfe_high:
                mfe_high = h

            exit_trend = (not np.isnan(e)) and (c < e)
            exit_giveback = (
                (not np.isnan(a)) and (not np.isnan(mfe_high))
                and (c < mfe_high - giveback_mult * a)
            )

            if exit_trend or exit_giveback:
                exits.iloc[i] = True
                in_position = False
                mfe_high = np.nan
        else:
            if not (np.isnan(e) or np.isnan(es) or np.isnan(rmax) or np.isnan(a)):
                cond_trend = c > e
                cond_slope = es > 0
                cond_new_high = c >= rmax

                if cond_trend and cond_slope and cond_new_high:
                    entries.iloc[i] = True
                    in_position = True
                    mfe_high = h

    return entries, exits