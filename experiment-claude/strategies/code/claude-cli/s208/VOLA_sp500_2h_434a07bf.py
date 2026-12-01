import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "pct_vol": (0.05, 0.40, "float"),
    "ma_n": (10, 100, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, vol_n, pct_vol, ma_n, hold_max):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada sobre las ultimas vol_n barras (ya cerradas)
    vol_now = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Percentil de la volatilidad actual dentro de las ultimas 750 barras (rolling, sin mirar futuro)
    lookback_vol = 750
    min_p_vol = max(vol_n * 3, 100)
    vol_pct_rank = vol_now.rolling(lookback_vol, min_periods=min_p_vol).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    # Actividad de tics: volumen medio corto vs volumen medio largo (250 barras)
    lookback_volu = 250
    tick_vol_short = volume.rolling(vol_n, min_periods=vol_n).mean()
    tick_vol_long = volume.rolling(lookback_volu, min_periods=max(vol_n, 50)).mean()

    # Media movil de tendencia
    sma = close.rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol_now": vol_now,
            "vol_pct_rank": vol_pct_rank,
            "tick_vol_short": tick_vol_short,
            "tick_vol_long": tick_vol_long,
            "sma": sma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, pct_vol, ma_n, hold_max):
    ind = indicators(df, vol_n, pct_vol, ma_n, hold_max)
    close = df["close"]

    valid = (
        ind["vol_pct_rank"].notna()
        & ind["tick_vol_short"].notna()
        & ind["tick_vol_long"].notna()
        & ind["sma"].notna()
    )

    entry_cond = (
        (ind["vol_pct_rank"] < pct_vol)
        & (ind["tick_vol_short"] < ind["tick_vol_long"])
        & (close > ind["sma"])
        & valid
    ).to_numpy()

    exit_cond_base = (
        (ind["vol_pct_rank"] > 0.7) | (close < ind["sma"])
    ).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond_base[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits