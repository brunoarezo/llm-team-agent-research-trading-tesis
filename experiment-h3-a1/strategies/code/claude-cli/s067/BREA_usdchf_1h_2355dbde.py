import pandas as pd

PARAM_SPACE = {
    "canal_n": (10, 40, "int"),
    "atr_n": (5, 30, "int"),
    "exit_n": (5, 30, "int"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, canal_n, atr_n, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_high = close.shift(1).rolling(canal_n).max()
    donchian_low = close.shift(1).rolling(exit_n).min()

    rng = high - low
    rng_avg = rng.rolling(atr_n).mean()
    rng_median = rng_avg.rolling(100).median()

    return pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
            "rng_avg": rng_avg,
            "rng_median": rng_median,
        },
        index=df.index,
    )


def generate_signals(df, canal_n, atr_n, exit_n, hold_max):
    ind = indicators(df, canal_n, atr_n, exit_n, hold_max)
    close = df["close"]

    raw_entry = (close > ind["donchian_high"]) & (ind["rng_avg"] > ind["rng_median"])
    raw_entry = raw_entry.fillna(False)

    exit_channel = (close < ind["donchian_low"]).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(len(df)):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if exit_channel.iloc[i] or bars_in_position >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits