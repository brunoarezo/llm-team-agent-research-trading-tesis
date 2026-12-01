import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (20, 120, "int"),   # dias ya cerrados usados para estimar sigma de dp
    "z": (0.5, 3.0, "float"),     # multiplicador de sigma para el umbral de desplazamiento anomalo
    "m": (0.2, 0.8, "float"),     # fraccion de dp que debe recuperarse para salir antes del horizonte
}


def indicators(df, n_dias, z, m):
    close = df["close"]
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)
    minute = pd.Series(idx.minute, index=idx)
    minutes_of_day = hour * 60 + minute
    date = pd.Series(idx.normalize(), index=idx)

    is_1500 = (hour == 15) & (minute == 0)
    is_1600 = (hour == 16) & (minute == 0)

    # valor de cierre de la barra que termina a las 15:00 y a las 16:00, por dia
    close_1500_daily = close[is_1500].groupby(date[is_1500]).last()
    close_1600_daily = close[is_1600].groupby(date[is_1600]).last()

    daily = pd.DataFrame({
        "close_1500": close_1500_daily,
        "close_1600": close_1600_daily,
    }).sort_index()

    daily["dp"] = daily["close_1600"] / daily["close_1500"] - 1.0
    # sigma solo con dias YA CERRADOS: se excluye el dia actual con shift(1)
    daily["sigma"] = daily["dp"].shift(1).rolling(window=n_dias, min_periods=n_dias).std()
    daily["threshold"] = -z * daily["sigma"]
    denom = daily["close_1500"] - daily["close_1600"]
    daily["target"] = daily["close_1600"] + m * denom

    out = pd.DataFrame(index=idx)
    out["close_1500"] = date.map(daily["close_1500"])
    out["close_1600"] = date.map(daily["close_1600"])
    out["dp"] = date.map(daily["dp"])
    out["sigma"] = date.map(daily["sigma"])
    out["threshold"] = date.map(daily["threshold"])
    out["target"] = date.map(daily["target"])

    denom_full = out["close_1500"] - out["close_1600"]
    denom_full = denom_full.where(denom_full != 0, np.nan)
    out["recovery_frac"] = (close - out["close_1600"]) / denom_full

    # causalidad estricta: cada valor solo puede existir desde el instante en que
    # la barra que lo origina ya ha cerrado dentro del mismo dia
    before_1500 = minutes_of_day < (15 * 60)
    before_1600 = minutes_of_day < (16 * 60)

    out.loc[before_1500, "close_1500"] = np.nan
    cols_1600 = ["close_1600", "dp", "sigma", "threshold", "target", "recovery_frac"]
    out.loc[before_1600, cols_1600] = np.nan

    return out


def generate_signals(df, n_dias, z, m):
    ind = indicators(df, n_dias, z, m)
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)
    minute = pd.Series(idx.minute, index=idx)

    is_entry_bar = (hour == 16) & (minute == 15)
    is_forced_exit_bar = (hour == 17) & (minute == 30)
    is_recovery_window = (
        ((hour == 16) & (minute.isin([30, 45])))
        | ((hour == 17) & (minute.isin([0, 15, 30])))
    )

    dp = ind["dp"]
    sigma = ind["sigma"]
    threshold = ind["threshold"]
    recovery_frac = ind["recovery_frac"]

    valid_entry_data = dp.notna() & sigma.notna() & threshold.notna()
    entries = is_entry_bar & valid_entry_data & (dp < threshold)
    entries = entries.fillna(False).astype(bool)

    recovery_exit = (
        is_recovery_window
        & recovery_frac.notna()
        & dp.notna()
        & (dp < 0)
        & (recovery_frac >= m)
    )
    recovery_exit = recovery_exit.fillna(False)

    exits = is_forced_exit_bar | recovery_exit
    exits = exits.fillna(False).astype(bool)

    return entries, exits