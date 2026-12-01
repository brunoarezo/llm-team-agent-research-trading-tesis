import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (2, 5, "int"),
    "ret_mult": (0.5, 3.0, "float"),
    "vol_win": (10, 40, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, n_bars, ret_mult, vol_win, hold_bars):
    open_ = df["open"]
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # retorno de una barra y su desviación típica sobre la ventana vol_win
    ret1 = close.pct_change()
    vol_std = ret1.rolling(vol_win).std()

    # racha de barras bajistas y retorno acumulado de las últimas n_bars barras
    bearish = (close < open_).astype(float)
    bearish_streak = bearish.rolling(n_bars).sum()
    cum_ret = close / close.shift(n_bars) - 1.0

    # el umbral se apoya en la volatilidad conocida ANTES de que empezara la
    # secuencia bajista (dato disponible en la barra i-n_bars, sin fuga futura)
    vol_std_prior = vol_std.shift(n_bars)
    cum_ret_threshold = -ret_mult * vol_std_prior

    # actividad de tics: primera y última barra de la secuencia, y su media,
    # comparadas con la media de tics previa a la secuencia
    vol_last = volume
    vol_first = volume.shift(n_bars - 1)
    vol_seq_mean = volume.rolling(n_bars).mean()
    vol_prior_mean = volume.shift(n_bars).rolling(vol_win).mean()

    # mínimo estructural previo a la secuencia (para descartar quiebres)
    low_prior_min = low.shift(n_bars).rolling(vol_win).min()

    # nivel objetivo de reversión: cierre de la barra anterior al inicio de
    # la secuencia bajista
    target_level = close.shift(n_bars)

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["cum_ret_threshold"] = cum_ret_threshold
    out["vol_std_prior"] = vol_std_prior
    out["bearish_streak"] = bearish_streak
    out["vol_last"] = vol_last
    out["vol_first"] = vol_first
    out["vol_seq_mean"] = vol_seq_mean
    out["vol_prior_mean"] = vol_prior_mean
    out["low_prior_min"] = low_prior_min
    out["target_level"] = target_level
    return out


def generate_signals(df, n_bars, ret_mult, vol_win, hold_bars):
    close = df["close"]

    ind = indicators(df, n_bars, ret_mult, vol_win, hold_bars)

    all_bearish = ind["bearish_streak"] == n_bars
    displacement_condition = ind["cum_ret"] < ind["cum_ret_threshold"]
    quiet_volume_condition = (ind["vol_last"] < ind["vol_first"]) & (
        ind["vol_seq_mean"] < ind["vol_prior_mean"]
    )
    no_breakdown_condition = close >= ind["low_prior_min"]

    entry_raw = (
        all_bearish
        & displacement_condition
        & quiet_volume_condition
        & no_breakdown_condition
    ).fillna(False)

    target_level = ind["target_level"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    target = np.nan

    close_vals = close.values
    entry_vals = entry_raw.values
    target_vals = target_level.values

    for i in range(n):
        if in_position:
            bars_held += 1
            reverted = (not np.isnan(target)) and (close_vals[i] > target)
            if reverted or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                target = np.nan
                bars_held = 0
        else:
            if entry_vals[i] and not np.isnan(target_vals[i]):
                entries.iloc[i] = True
                in_position = True
                target = target_vals[i]
                bars_held = 0

    return entries, exits