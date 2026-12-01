import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_entry": (1.0, 3.0, "float"),
    "k_exit": (0.0, 0.75, "float"),
    "sig_win": (20, 150, "int"),
    "acum_win": (2, 8, "int"),
    "asim_mult": (1.0, 2.5, "float"),
}


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, k_entry, k_exit, sig_win, acum_win, asim_mult):
    a, b = _align(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b
    d = spread.diff()

    sigma_d = d.rolling(sig_win, min_periods=sig_win).std()
    cum_d = d.rolling(acum_win, min_periods=acum_win).sum()

    scale = sigma_d * np.sqrt(acum_win)
    thr_entry = k_entry * scale
    thr_exit = k_exit * scale

    vol_a_sig_mean = a["volume"].rolling(sig_win, min_periods=sig_win).mean()
    vol_b_sig_mean = b["volume"].rolling(sig_win, min_periods=sig_win).mean()
    vol_a_acum_mean = a["volume"].rolling(acum_win, min_periods=acum_win).mean()
    vol_b_acum_mean = b["volume"].rolling(acum_win, min_periods=acum_win).mean()

    asim_a = vol_a_acum_mean > (asim_mult * vol_a_sig_mean)
    asim_b = vol_b_acum_mean > (asim_mult * vol_b_sig_mean)

    out = pd.DataFrame(
        {
            "spread": spread,
            "d": d,
            "sigma_d": sigma_d,
            "cum_d": cum_d,
            "thr_entry": thr_entry,
            "thr_exit": thr_exit,
            "vol_a_sig_mean": vol_a_sig_mean,
            "vol_b_sig_mean": vol_b_sig_mean,
            "vol_a_acum_mean": vol_a_acum_mean,
            "vol_b_acum_mean": vol_b_acum_mean,
            "asim_a": asim_a,
            "asim_b": asim_b,
        },
        index=a.index,
    )
    return out


def generate_signals(df_a, df_b, k_entry, k_exit, sig_win, acum_win, asim_mult):
    ind = indicators(df_a, df_b, k_entry, k_exit, sig_win, acum_win, asim_mult)

    cum_d = ind["cum_d"]
    thr_entry = ind["thr_entry"]
    thr_exit = ind["thr_exit"]
    asim_a = ind["asim_a"].fillna(False)
    asim_b = ind["asim_b"].fillna(False)

    valid = cum_d.notna() & thr_entry.notna()

    # Spread barato (largo): A se desplomó solo (flujo asimétrico en A, no en B).
    raw_entry_long = valid & (cum_d < -thr_entry) & asim_a & (~asim_b)
    # Spread caro (corto): B se desplomó solo (flujo asimétrico en B, no en A).
    raw_entry_short = valid & (cum_d > thr_entry) & asim_b & (~asim_a)

    raw_exit_long = valid & (cum_d >= -thr_exit)
    raw_exit_short = valid & (cum_d <= thr_exit)

    # Salida adicional por tiempo máximo en posición, derivada de sig_win
    # (ventana de referencia de volatilidad/actividad), sin nuevos parámetros libres.
    hold_max = int(sig_win)
    n = len(ind)
    positions = np.arange(n)

    long_entry_pos = pd.Series(
        np.where(raw_entry_long.values, positions, np.nan), index=ind.index
    ).ffill()
    bars_since_long = positions - long_entry_pos.values
    hold_exit_long = pd.Series(
        np.where(np.isnan(long_entry_pos.values), False, bars_since_long >= hold_max),
        index=ind.index,
    )

    short_entry_pos = pd.Series(
        np.where(raw_entry_short.values, positions, np.nan), index=ind.index
    ).ffill()
    bars_since_short = positions - short_entry_pos.values
    hold_exit_short = pd.Series(
        np.where(np.isnan(short_entry_pos.values), False, bars_since_short >= hold_max),
        index=ind.index,
    )

    raw_exit_long = raw_exit_long | hold_exit_long
    raw_exit_short = raw_exit_short | hold_exit_short

    # Prioridad estricta para garantizar exclusividad total entre las cuatro series.
    entries_long = raw_entry_long.fillna(False)
    entries_short = raw_entry_short.fillna(False) & (~entries_long)
    exits_long = raw_exit_long.fillna(False) & (~entries_long) & (~entries_short)
    exits_short = (
        raw_exit_short.fillna(False)
        & (~entries_long)
        & (~entries_short)
        & (~exits_long)
    )

    return entries_long, exits_long, entries_short, exits_short