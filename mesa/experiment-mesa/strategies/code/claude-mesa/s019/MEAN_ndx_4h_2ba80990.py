import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ovn_sigma": (0.3, 2.0, "float"),
    "sigma_win": (10, 80, "int"),
    "hold_bars": (1, 3, "int"),
    "tp_frac": (0.1, 1.0, "float"),
    "stop_frac": (0.5, 3.0, "float"),
}


def _compute_core(df, ovn_sigma, sigma_win):
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)
    is_entry_bar = hour == 8

    # r_ovn definido solo en la barra de 08:00: close(08:00 dia d) / close(20:00 dia d-1) - 1
    # con barras cada 4h, 20:00(d-1) esta 3 barras antes de 08:00(d) (20->00->04->08).
    r_ovn_raw = close / close.shift(3) - 1.0
    r_ovn = r_ovn_raw.where(is_entry_bar)

    # Serie compacta solo con los valores de r_ovn en las barras de 08:00, en orden temporal.
    r_sub = r_ovn.dropna()

    # s(d): desviacion tipica de los ultimos sigma_win valores de r_ovn terminando en d-1.
    # rolling().std() en r_sub ya es causal (usa valores pasados de la subserie); el shift(1)
    # excluye el valor del propio dia d.
    s_sub = r_sub.rolling(window=sigma_win, min_periods=sigma_win).std()
    s_sub = s_sub.shift(1)

    # Se vuelve a alinear con el indice completo del df; queda NaN fuera de las barras de 08:00.
    s_full = s_sub.reindex(df.index)

    z = pd.Series(np.nan, index=df.index)
    valid = s_full > 0
    z.loc[valid] = r_ovn.loc[valid] / s_full.loc[valid]

    return r_ovn, s_full, z, is_entry_bar


def indicators(df, ovn_sigma, sigma_win, hold_bars, tp_frac, stop_frac):
    r_ovn, s_full, z, is_entry_bar = _compute_core(df, ovn_sigma, sigma_win)

    threshold = -1.0 * ovn_sigma * s_full

    out = pd.DataFrame(
        {
            "r_ovn": r_ovn,
            "s_ovn": s_full,
            "z_ovn": z,
            "entry_threshold": threshold,
            "abs_r_ovn": r_ovn.abs(),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ovn_sigma, sigma_win, hold_bars, tp_frac, stop_frac):
    r_ovn, s_full, z, is_entry_bar = _compute_core(df, ovn_sigma, sigma_win)

    n = len(df)
    close_arr = df["close"].to_numpy(dtype=float)

    s_arr = s_full.to_numpy(dtype=float)
    r_arr = r_ovn.to_numpy(dtype=float)
    entry_bar_arr = is_entry_bar.to_numpy(dtype=bool)

    valid_s = ~np.isnan(s_arr) & (s_arr > 0)
    cond_arr = np.zeros(n, dtype=bool)
    cond_arr[valid_s] = r_arr[valid_s] <= (-ovn_sigma * s_arr[valid_s])
    entry_cond = entry_bar_arr & cond_arr & ~np.isnan(r_arr)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_price = 0.0
    target_price = 0.0
    stop_price = 0.0

    for i in range(n):
        c = close_arr[i]

        if in_position:
            bars_since_entry += 1
            hit_tp = c >= target_price
            hit_sl = c <= stop_price
            hit_time = bars_since_entry >= hold_bars
            if hit_tp or hit_sl or hit_time:
                exits[i] = True
                in_position = False

        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                entry_price = c
                abs_r = abs(r_arr[i])
                target_price = entry_price * (1.0 + tp_frac * abs_r)
                stop_price = entry_price * (1.0 - stop_frac * abs_r)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s