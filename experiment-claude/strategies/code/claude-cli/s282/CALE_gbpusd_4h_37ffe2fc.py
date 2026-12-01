import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.2, 2.5, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (1, 6, "int"),
    "max_tue_bars": (1, 6, "int"),
}


def _monday_return(df):
    """Retorno diario del último lunes completo: close(último bar 4h del lunes) / close(último bar del viernes anterior) - 1.
    Se calcula únicamente con barras ya cerradas y se propaga hacia adelante (sin mirar al futuro):
    el valor queda disponible desde la barra siguiente al cierre del lunes."""
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6
    close = df["close"]

    is_monday = dow == 0
    is_friday = dow == 4

    # último close de cada lunes (por fecha calendario) y último close de cada viernes
    dates = idx.date
    monday_last_close = pd.Series(np.where(is_monday, close.values, np.nan), index=idx)
    monday_last_close = monday_last_close.groupby(dates).ffill()

    friday_last_close = pd.Series(np.where(is_friday, close.values, np.nan), index=idx)
    friday_last_close = friday_last_close.groupby(dates).ffill()
    # propagar el último cierre de viernes conocido hacia adelante en el tiempo (dato ya pasado, no futuro)
    friday_last_close = friday_last_close.ffill()

    # marca del último bar del lunes (fin de día lunes) para saber cuándo "se cierra" el retorno
    monday_close_flag = is_monday & (pd.Series(dow, index=idx).groupby(dates).transform(lambda s: s.index == s.index.max())).values

    r_mon_at_close = pd.Series(np.nan, index=idx)
    valid_close = monday_close_flag & friday_last_close.notna()
    r_mon_at_close.loc[valid_close] = (
        monday_last_close.loc[valid_close] / friday_last_close.loc[valid_close] - 1.0
    )

    # el retorno del lunes queda "conocido" recién en la barra siguiente a su cierre;
    # se propaga (ffill) desde ahí y se desplaza una posición para no usarlo en la propia barra de cierre del lunes.
    r_mon_known = r_mon_at_close.shift(1).ffill()
    return r_mon_known


def indicators(df, k_sigma, n_vol, hold_bars, max_tue_bars):
    close = df["close"]
    daily_ret = close.pct_change()

    idx = df.index
    dow = idx.dayofweek
    dates = idx.date

    # desviación de retornos diarios (barra a barra 4h como proxy) usando solo información pasada
    vol = daily_ret.rolling(n_vol, min_periods=n_vol).std()
    vol = vol.shift(1)  # solo datos ya cerrados antes de la barra actual

    r_mon = _monday_return(df)
    thr = k_sigma * vol

    is_tuesday = dow == 1
    tuesday_bar_num = pd.Series(np.arange(len(idx)), index=idx).groupby(dates).transform(
        lambda s: s.rank(method="first").astype(int) - 1
    )
    is_first_tuesday_bar = is_tuesday & (tuesday_bar_num == 0)

    out = pd.DataFrame({
        "daily_ret": daily_ret,
        "vol_diaria": vol,
        "r_lun": r_mon,
        "umbral_neg": -thr,
        "is_tuesday": is_tuesday.astype(int),
        "is_first_tuesday_bar": is_first_tuesday_bar.astype(int),
        "tuesday_bar_num": tuesday_bar_num,
    }, index=idx)
    return out


def generate_signals(df, k_sigma, n_vol, hold_bars, max_tue_bars):
    ind = indicators(df, k_sigma, n_vol, hold_bars, max_tue_bars)

    idx = df.index
    dow = idx.dayofweek
    dates = idx.date

    entries = (
        (ind["is_first_tuesday_bar"] == 1)
        & ind["r_lun"].notna()
        & ind["umbral_neg"].notna()
        & (ind["r_lun"] < ind["umbral_neg"])
    )
    entries = entries.fillna(False)

    is_tuesday = (dow == 1)
    tuesday_bar_num = ind["tuesday_bar_num"]

    n = len(idx)
    entry_positions = np.flatnonzero(entries.values)

    exits = pd.Series(False, index=idx)

    for pos in entry_positions:
        exit_pos = min(pos + hold_bars, n - 1)
        # buscar el límite: fin del martes (última barra con dow==1 de esa fecha) o cap de barras
        entry_date = dates[pos]
        # cap adicional de barras dentro del martes
        cap_pos = pos
        j = pos
        count = 0
        while j < n - 1 and dates[j] == entry_date and count < max_tue_bars:
            j += 1
            count += 1
        end_of_tuesday_pos = j if dates[j] != entry_date or j == n - 1 else j

        # límite real: el mínimo entre hold_bars adelante y el final de la ventana del martes permitida
        candidate = min(exit_pos, end_of_tuesday_pos)
        candidate = max(candidate, pos)  # no puede ser antes de la entrada
        if candidate == pos:
            candidate = min(pos + 1, n - 1)
        exits.iloc[candidate] = True

    return entries, exits