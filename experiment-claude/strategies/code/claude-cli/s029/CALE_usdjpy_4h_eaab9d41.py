import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.3, 3.0, "float"),
    "vol_n": (5, 40, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, umbral_ret, vol_n, tp_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    day_key = pd.Series(idx.normalize(), index=idx)

    # Retorno de la sesion completa (primera->ultima barra del dia). Esta
    # cifra solo queda "cerrada" cuando el dia termina; nunca se usa para
    # decidir sobre barras de ese mismo dia, solo para dias posteriores
    # (via el shift(1) diario de mas abajo).
    first_close = close.groupby(day_key).transform("first")
    last_close = close.groupby(day_key).transform("last")
    full_day_return = last_close / first_close - 1.0

    daily = pd.DataFrame(
        {"ret": full_day_return.values, "dow": idx.dayofweek},
        index=day_key.values,
    )
    daily = daily[~pd.Index(day_key.values).duplicated(keep="first")]
    daily = daily.sort_index()

    # Se usa shift(1) (pasado), nunca shift(-n): el retorno y el dow de la
    # sesion previa completa, y la vol de las vol_n sesiones anteriores a
    # esa (todo estrictamente anterior al dia en curso).
    prev_ret = daily["ret"].shift(1)
    prev_dow = daily["dow"].shift(1)
    vol = daily["ret"].shift(1).rolling(vol_n, min_periods=vol_n).std()

    session_return = day_key.map(prev_ret)
    prev_session_dow = day_key.map(prev_dow)
    vol_std = day_key.map(vol)
    threshold = -umbral_ret * vol_std

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(
        {
            "session_return": session_return,
            "prev_session_dow": prev_session_dow,
            "vol_std": vol_std,
            "threshold": threshold,
            "atr": atr,
        },
        index=idx,
    )
    return out


def generate_signals(df, umbral_ret, vol_n, tp_atr, atr_n):
    ind = indicators(df, umbral_ret, vol_n, tp_atr, atr_n)
    idx = df.index
    dow = idx.dayofweek

    day_key = pd.Series(idx.normalize(), index=idx)
    is_first_bar_of_day = (~day_key.duplicated(keep="first")).values
    is_last_bar_of_day = (~day_key.duplicated(keep="last")).values

    is_monday_open = (dow == 0) & is_first_bar_of_day

    weak_friday_close = (
        ind["session_return"].notna()
        & ind["vol_std"].notna()
        & (ind["prev_session_dow"] == 4)
        & (ind["session_return"] < ind["threshold"])
    ).values

    entries = pd.Series(is_monday_open & weak_friday_close, index=idx)

    close = df["close"].values
    high = df["high"].values
    atr = ind["atr"].values
    is_wed_last_bar = (dow == 2) & is_last_bar_of_day

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)
    entries_arr = entries.values

    in_trade = False
    target_price = np.nan

    for i in range(n):
        if not in_trade:
            if entries_arr[i]:
                in_trade = True
                atr_i = atr[i]
                if np.isnan(atr_i):
                    target_price = np.inf
                else:
                    target_price = close[i] + tp_atr * atr_i
        else:
            hit_tp = high[i] >= target_price
            hit_deadline = is_wed_last_bar[i]
            if hit_tp or hit_deadline:
                exits_arr[i] = True
                in_trade = False

    exits = pd.Series(exits_arr, index=idx)
    return entries, exits