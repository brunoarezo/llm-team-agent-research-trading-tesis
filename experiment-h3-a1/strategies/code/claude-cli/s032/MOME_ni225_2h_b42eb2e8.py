import pandas as pd

PARAM_SPACE = {
    "n_rapida": (5, 30, "int"),
    "n_lenta": (20, 80, "int"),
    "n_conf": (2, 15, "int"),
    "n_stop": (5, 40, "int"),
}


def indicators(df, n_rapida, n_lenta, n_conf, n_stop):
    close = df["close"]

    fast_ma = close.rolling(window=n_rapida, min_periods=n_rapida).mean()
    slow_ma = close.rolling(window=n_lenta, min_periods=n_lenta).mean()
    cum_return_conf = close.pct_change(periods=n_conf)
    stop_level = close.shift(1).rolling(window=n_stop, min_periods=n_stop).min()

    return pd.DataFrame(
        {
            "fast_ma": fast_ma,
            "slow_ma": slow_ma,
            "cum_return_conf": cum_return_conf,
            "stop_level": stop_level,
        },
        index=df.index,
    )


def generate_signals(df, n_rapida, n_lenta, n_conf, n_stop):
    ind = indicators(df, n_rapida, n_lenta, n_conf, n_stop)

    fast_ma = ind["fast_ma"]
    slow_ma = ind["slow_ma"]
    cum_return_conf = ind["cum_return_conf"]
    stop_level = ind["stop_level"]
    close = df["close"]

    cross_up = (fast_ma > slow_ma) & (fast_ma.shift(1) <= slow_ma.shift(1))
    cross_down = (fast_ma < slow_ma) & (fast_ma.shift(1) >= slow_ma.shift(1))

    entries = cross_up & (cum_return_conf > 0)
    exits = cross_down | (close < stop_level)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits