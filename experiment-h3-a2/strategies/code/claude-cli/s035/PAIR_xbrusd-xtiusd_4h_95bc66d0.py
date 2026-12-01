import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "n_media": (150, 900, "int"),
    "k_entry": (1.2, 4.0, "float"),
    "k_exit": (0.0, 1.5, "float"),
    "hold_bars": (30, 400, "int"),
}


def _spread_frame(df_a, df_b, n_media, k_entry, k_exit):
    """Alinea las dos series de cierre y construye el spread log y sus bandas.
    Solo usa información pasada y presente (rolling estándar, sin center)."""
    common_index = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[common_index, "close"].astype(float)
    close_b = df_b.loc[common_index, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    sigma = spread.rolling(window=n_media, min_periods=n_media).std()

    upper_entry = media + k_entry * sigma
    lower_entry = media - k_entry * sigma
    upper_exit = media + k_exit * sigma
    lower_exit = media - k_exit * sigma
    zscore = (spread - media) / sigma

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
            "upper_entry": upper_entry,
            "lower_entry": lower_entry,
            "upper_exit": upper_exit,
            "lower_exit": lower_exit,
        },
        index=common_index,
    )
    return out


def indicators(df_a, df_b, n_media, k_entry, k_exit, hold_bars):
    return _spread_frame(df_a, df_b, n_media, k_entry, k_exit)


def generate_signals(df_a, df_b, n_media, k_entry, k_exit, hold_bars):
    ind = _spread_frame(df_a, df_b, n_media, k_entry, k_exit)
    idx = ind.index
    n = len(idx)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    spread = ind["spread"].to_numpy()
    lower_entry = ind["lower_entry"].to_numpy()
    upper_entry = ind["upper_entry"].to_numpy()
    lower_exit = ind["lower_exit"].to_numpy()
    upper_exit = ind["upper_exit"].to_numpy()
    valid = ~np.isnan(lower_entry) & ~np.isnan(upper_entry) & ~np.isnan(spread)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        if not valid[i]:
            continue

        if state == 0:
            if spread[i] < lower_entry[i]:
                entries_long[i] = True
                state = 1
                entry_bar = i
            elif spread[i] > upper_entry[i]:
                entries_short[i] = True
                state = -1
                entry_bar = i

        elif state == 1:
            bars_held = i - entry_bar
            if spread[i] >= lower_exit[i] or bars_held >= hold_bars:
                exits_long[i] = True
                state = 0
                entry_bar = -1

        elif state == -1:
            bars_held = i - entry_bar
            if spread[i] <= upper_exit[i] or bars_held >= hold_bars:
                exits_short[i] = True
                state = 0
                entry_bar = -1

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short