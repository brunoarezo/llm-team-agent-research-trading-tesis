import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_mom": (20, 80, "int"),
    "n_vol": (10, 40, "int"),
    "frac_up": (0.4, 0.8, "float"),
    "hold_max": (20, 150, "int"),
}


def indicators(df, n_mom, n_vol, frac_up, hold_max):
    close = df["close"]
    volume = df["volume"]

    n_mom = int(n_mom)
    n_vol = int(n_vol)
    hold_max = int(hold_max)

    # Media móvil de momentum y su valor hace n_mom/3 barras (sin mirar al futuro)
    ma_mom = close.rolling(n_mom).mean()
    lag = max(1, n_mom // 3)
    ma_mom_prev = ma_mom.shift(lag)
    ma_mom_slope = ma_mom - ma_mom_prev

    # Retorno acumulado de las últimas n_mom barras
    cum_ret = close / close.shift(n_mom) - 1.0

    # Participación: mediana de volumen reciente vs. la ventana previa no solapada
    vol_median_recent = volume.rolling(n_vol).median()
    vol_median_prior = volume.shift(n_vol).rolling(n_vol * 3).median()
    vol_participation = vol_median_recent - vol_median_prior

    # Trayectoria: fracción de cierres al alza en las últimas n_vol barras
    up_closes = (close > close.shift(1)).astype(float)
    up_frac = up_closes.rolling(n_vol).sum() / float(n_vol)

    out = pd.DataFrame(index=df.index)
    out["ma_mom"] = ma_mom
    out["ma_mom_prev"] = ma_mom_prev
    out["ma_mom_slope"] = ma_mom_slope
    out["cum_ret"] = cum_ret
    out["vol_median_recent"] = vol_median_recent
    out["vol_median_prior"] = vol_median_prior
    out["vol_participation"] = vol_participation
    out["up_frac"] = up_frac
    return out


def generate_signals(df, n_mom, n_vol, frac_up, hold_max):
    n_mom = int(n_mom)
    n_vol = int(n_vol)
    hold_max = int(hold_max)

    ind = indicators(df, n_mom, n_vol, frac_up, hold_max)
    close = df["close"]

    cond_trend = close > ind["ma_mom"]
    cond_slope = ind["ma_mom_slope"] > 0
    cond_ret = ind["cum_ret"] > 0
    cond_vol_up = ind["vol_median_recent"] > ind["vol_median_prior"]
    cond_path = ind["up_frac"] >= frac_up

    entry_cond = (cond_trend & cond_slope & cond_ret & cond_vol_up & cond_path).fillna(False).to_numpy()

    exit_trend = (close < ind["ma_mom"]).fillna(False).to_numpy()
    exit_vol_down = (ind["vol_median_recent"] < ind["vol_median_prior"]).fillna(False).to_numpy()

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if exit_trend[i] or exit_vol_down[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits