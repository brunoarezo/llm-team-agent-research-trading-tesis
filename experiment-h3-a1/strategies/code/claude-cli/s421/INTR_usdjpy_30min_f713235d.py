import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "asia_start_hour": (0, 4, "int"),
    "asia_weak_thr": (0.0003, 0.004, "float"),
    "hold_bars": (1, 10, "int"),
    "max_range_mult": (1.2, 4.0, "float"),
}


def _session_stats(df, asia_start_hour):
    """Para cada barra, calcula ret_asia de la sesión asiática previa
    (ya cerrada) y marca la primera barra posterior a esa ventana."""
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    asia_end_hour = (asia_start_hour + 6) % 24
    # La ventana asiática no cruza medianoche en este diseño simple
    # (asia_start_hour in [0,4], +6 <= 10), así que queda dentro del mismo día.
    in_asia = (hours >= asia_start_hour) & (hours < asia_end_hour)

    df_tmp = pd.DataFrame(index=idx)
    df_tmp["date"] = dates
    df_tmp["in_asia"] = in_asia
    df_tmp["close"] = df["close"].values

    ret_asia = pd.Series(np.nan, index=idx)
    is_first_post = pd.Series(False, index=idx)

    for day, grp in df_tmp.groupby("date"):
        asia_grp = grp[grp["in_asia"]]
        if len(asia_grp) == 0:
            continue
        first_close = asia_grp["close"].iloc[0]
        last_close = asia_grp["close"].iloc[-1]
        if first_close == 0 or pd.isna(first_close):
            continue
        r = last_close / first_close - 1.0
        last_asia_ts = asia_grp.index[-1]
        # barras del mismo día posteriores a la última barra asiática
        post_grp = grp[grp.index > last_asia_ts]
        if len(post_grp) == 0:
            continue
        first_post_ts = post_grp.index[0]
        # El ret_asia y el flag solo se asignan a la barra de entrada,
        # usando información de la sesión asiática YA CERRADA (sin leakage,
        # porque first_post_ts es posterior a last_asia_ts).
        ret_asia.loc[first_post_ts] = r
        is_first_post.loc[first_post_ts] = True

    return ret_asia, is_first_post


def indicators(df, asia_start_hour, asia_weak_thr, hold_bars, max_range_mult):
    ret_asia, is_first_post = _session_stats(df, asia_start_hour)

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
    # ATR calculado con barras pasadas y desplazado una barra: en la barra
    # de entrada usamos el ATR ya conocido antes de que la barra se forme.
    atr48 = tr.rolling(window=48, min_periods=48).mean().shift(1)

    bar_range = high - low

    out = pd.DataFrame(index=df.index)
    out["ret_asia"] = ret_asia
    out["is_first_post_asia"] = is_first_post.astype(float)
    out["atr48_shifted"] = atr48
    out["bar_range"] = bar_range
    out["range_over_atr"] = bar_range / atr48.replace(0, np.nan)
    return out


def generate_signals(df, asia_start_hour, asia_weak_thr, hold_bars, max_range_mult):
    ind = indicators(df, asia_start_hour, asia_weak_thr, hold_bars, max_range_mult)

    is_first_post = ind["is_first_post_asia"] > 0.5
    ret_asia = ind["ret_asia"]
    range_ok = ind["bar_range"] <= (max_range_mult * ind["atr48_shifted"])

    weak_yen = ret_asia <= -asia_weak_thr

    entries = is_first_post & weak_yen.fillna(False) & range_ok.fillna(False)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.values)
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits