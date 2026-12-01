import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (20, 200, "int"),
    "regime_len": (100, 1000, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def indicators(df_a, df_b, z_len, regime_len, z_entry, z_exit, z_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    mean = spread.rolling(z_len, min_periods=z_len).mean()
    std = spread.rolling(z_len, min_periods=z_len).std()
    z = (spread - mean) / std

    # percentil del nivel actual de desviación dentro de su propia historia
    # reciente (regime_len barras), sin usar información futura
    vol_rank = std.rolling(regime_len, min_periods=regime_len).apply(
        lambda w: (w <= w[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_len, regime_len, z_entry, z_exit, z_stop):
    ind = indicators(df_a, df_b, z_len, regime_len, z_entry, z_exit, z_stop)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    valid = z.notna() & vol_rank.notna()
    regime_ok = vol_rank <= 0.9  # no operar si la vol del spread está en el decil superior

    long_entries = valid & regime_ok & (z < -z_entry)
    long_exits = valid & ((z >= -z_exit) | (z < -z_stop))

    short_entries = valid & regime_ok & (z > z_entry)
    short_exits = valid & ((z <= z_exit) | (z > z_stop))

    long_entries = long_entries & ~short_entries
    short_entries = short_entries & ~long_entries

    long_entries = long_entries.fillna(False)
    long_exits = long_exits.fillna(False)
    short_entries = short_entries.fillna(False)
    short_exits = short_exits.fillna(False)

    return long_entries, long_exits, short_entries, short_exits