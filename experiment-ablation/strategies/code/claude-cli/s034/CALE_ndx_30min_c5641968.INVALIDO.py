import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_pct": (0.1, 2.0, "float"),   # caida minima de la primera barra del lunes, en % (valor positivo)
    "mult_vol": (1.0, 3.0, "float"),     # multiplo de la mediana de volumen historica exigido
    "lookback": (4, 26, "int"),          # semanas hacia atras para la mediana de volumen
    "n_barras": (2, 10, "int"),          # barras de 30min que se mantiene la posicion
}


def _first_bar_monday_mask(df):
    # Lunes = weekday 0. Primera barra regular Nasdaq: 13:30-14:00 UTC (horario verano EEUU).
    tod = df.index.hour * 60 + df.index.minute
    is_monday = df.index.weekday == 0
    return is_monday & (tod == 13 * 60 + 30)


def _monday_session_tod_bounds():
    # Sesion regular Nasdaq en horario de verano: 13:30 a 20:00 UTC.
    # tod = minutos desde medianoche del inicio de cada barra de 30min.
    return 13 * 60 + 30, 19 * 60 + 30  # ultima barra empieza a las 19:30 (cierra a las 20:00)


def indicators(df, umbral_pct, mult_vol, lookback, n_barras):
    fb_mask = _first_bar_monday_mask(df)

    ret_first_bar_pct = pd.Series(np.nan, index=df.index)
    ret_first_bar_pct.loc[fb_mask] = (
        (df.loc[fb_mask, "close"] - df.loc[fb_mask, "open"]) / df.loc[fb_mask, "open"]
    ) * 100.0

    vol_first_bar = pd.Series(np.nan, index=df.index)
    vol_first_bar.loc[fb_mask] = df.loc[fb_mask, "volume"]

    # Mediana historica del volumen de la primera barra del lunes, usando solo semanas anteriores.
    vol_fb_only = vol_first_bar.dropna().sort_index()
    vol_median_only = vol_fb_only.shift(1).rolling(window=lookback, min_periods=lookback).median()
    vol_median_hist = pd.Series(np.nan, index=df.index)
    vol_median_hist.loc[vol_median_only.index] = vol_median_only.values

    vol_ratio = vol_first_bar / vol_median_hist

    out = pd.DataFrame(
        {
            "ret_first_bar_pct": ret_first_bar_pct,
            "vol_first_bar": vol_first_bar,
            "vol_median_hist": vol_median_hist,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_pct, mult_vol, lookback, n_barras):
    ind = indicators(df, umbral_pct, mult_vol, lookback, n_barras)
    fb_mask = _first_bar_monday_mask(df)

    cond_ret = ind["ret_first_bar_pct"] < -umbral_pct
    cond_vol = ind["vol_first_bar"] >= (mult_vol * ind["vol_median_hist"])

    entries = (fb_mask & cond_ret.fillna(False) & cond_vol.fillna(False)).fillna(False)
    entries = entries.astype(bool)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    high = df["high"].to_numpy()
    tod = (df.index.hour * 60 + df.index.minute).to_numpy()
    dates = df.index.normalize().to_numpy()
    _, session_last_tod = _monday_session_tod_bounds()

    entry_positions = np.flatnonzero(entries.to_numpy())

    for i in entry_positions:
        entry_high = high[i]
        entry_date = dates[i]

        last_valid = i
        exit_j = None
        j = i + 1
        while j < n and dates[j] == entry_date and tod[j] <= session_last_tod:
            if high[j] > entry_high:
                exit_j = j
                break
            if (j - i) >= n_barras:
                exit_j = j
                break
            last_valid = j
            j += 1

        if exit_j is None:
            exit_j = last_valid if last_valid != i else min(i + 1, n - 1)

        exits.iloc[exit_j] = True

    return entries, exits