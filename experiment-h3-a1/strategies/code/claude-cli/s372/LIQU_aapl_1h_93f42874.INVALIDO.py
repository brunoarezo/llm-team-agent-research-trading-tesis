import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_sigma": (0.5, 3.0, "float"),
    "ventana_sigma": (10, 90, "int"),
    "mult_vol": (0.8, 3.0, "float"),
    "hold_bars": (1, 5, "int"),
}


def _session_last_bar_mask(df):
    # Marca la última barra de cada sesión regular (cambio de día calendario
    # entre la barra actual y la siguiente barra conocida).
    dates = df.index.normalize()
    next_date = pd.Series(dates, index=df.index).shift(-1)
    # La última barra conocida del dataframe también se considera cierre de sesión.
    is_last_of_session = (next_date != pd.Series(dates, index=df.index)) | next_date.isna()
    return is_last_of_session.fillna(False)


def _session_first_bar_mask(df):
    dates = df.index.normalize()
    prev_date = pd.Series(dates, index=df.index).shift(1)
    is_first_of_session = (prev_date != pd.Series(dates, index=df.index)) | prev_date.isna()
    return is_first_of_session.fillna(False)


def indicators(df, umbral_sigma, ventana_sigma, mult_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    last_mask = _session_last_bar_mask(df)

    # Serie de retornos solo en barras de cierre de sesión (NaN en el resto),
    # usando únicamente información ya conocida en cada barra.
    ret_last = ret.where(last_mask)
    vol_last = volume.where(last_mask)

    # Estadísticos calculados exclusivamente sobre barras de cierre pasadas,
    # sin mirar la barra actual (shift(1) antes de rolling).
    ret_last_ffill = ret_last.ffill()
    vol_last_ffill = vol_last.ffill()

    sigma_ret_last = ret_last_ffill.shift(1).rolling(
        window=ventana_sigma, min_periods=max(5, ventana_sigma // 3)
    ).std()

    median_vol_last = vol_last_ffill.shift(1).rolling(
        window=ventana_sigma, min_periods=max(5, ventana_sigma // 3)
    ).median()

    z_ret = ret / sigma_ret_last.replace(0, np.nan)
    vol_ratio = volume / median_vol_last.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret_bar"] = ret
    out["is_last_bar"] = last_mask.astype(int)
    out["is_first_bar"] = _session_first_bar_mask(df).astype(int)
    out["sigma_ret_last"] = sigma_ret_last
    out["median_vol_last"] = median_vol_last
    out["z_ret"] = z_ret
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, umbral_sigma, ventana_sigma, mult_vol, hold_bars):
    ind = indicators(df, umbral_sigma, ventana_sigma, mult_vol, hold_bars)

    last_mask = ind["is_last_bar"].astype(bool)
    first_mask = ind["is_first_bar"].astype(bool)

    cond_shock = ind["z_ret"] <= -umbral_sigma
    cond_vol = ind["vol_ratio"] >= mult_vol

    entries_signal = last_mask & cond_shock & cond_vol
    entries_signal = entries_signal.fillna(False)

    n = len(df)
    pos_first = np.where(first_mask.values)[0]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entries_signal.values)[0]

    for ep in entry_positions:
        # Buscar la primera barra de sesión siguiente estrictamente posterior
        # a la barra de entrada (uso de información ya disponible al momento
        # de disparar, sin mirar al futuro al generar la entrada).
        later_firsts = pos_first[pos_first > ep]
        if len(later_firsts) == 0:
            continue
        start_idx = later_firsts[0]
        exit_idx = min(start_idx + hold_bars - 1, n - 1)
        entries.iloc[ep] = True
        exits.iloc[exit_idx] = True

    return entries, exits