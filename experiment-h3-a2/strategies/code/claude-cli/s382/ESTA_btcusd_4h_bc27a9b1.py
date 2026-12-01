import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (60, 250, "int"),
    "k_sigma": (0.5, 2.0, "float"),
    "trend_len": (90, 300, "int"),
    "stop_sigma": (2.0, 5.0, "float"),
    "h_lunes": (4, 20, "int"),
}


def _is_weekend(idx):
    dow = idx.dayofweek
    return (dow == 5) | (dow == 6)


def _friday_close_series(df):
    # Para cada barra, devuelve el close de la ultima barra del viernes
    # anterior a esa barra (conocido ya en el momento de evaluar la barra).
    idx = df.index
    dow = idx.dayofweek
    is_friday = dow == 4
    friday_close = pd.Series(np.where(is_friday, df["close"].values, np.nan), index=idx)
    friday_close = friday_close.ffill()
    return friday_close


def indicators(df, vol_len, k_sigma, trend_len, stop_sigma, h_lunes):
    close = df["close"]

    ret_4h = close.pct_change()
    vol = ret_4h.rolling(vol_len, min_periods=vol_len).std()

    friday_close = _friday_close_series(df)
    cum_ret_from_friday = close / friday_close - 1.0

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()

    is_weekend = pd.Series(_is_weekend(df.index), index=df.index)

    threshold_entry = -k_sigma * vol
    threshold_stop = -stop_sigma * vol

    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_monday_after_h = (dow == 0) & (hour >= h_lunes)

    out = pd.DataFrame(index=df.index)
    out["ret_4h"] = ret_4h
    out["vol"] = vol
    out["friday_close"] = friday_close
    out["cum_ret_from_friday"] = cum_ret_from_friday
    out["sma_trend"] = sma_trend
    out["is_weekend"] = is_weekend
    out["threshold_entry"] = threshold_entry
    out["threshold_stop"] = threshold_stop
    out["is_monday_after_h"] = is_monday_after_h
    return out


def generate_signals(df, vol_len, k_sigma, trend_len, stop_sigma, h_lunes):
    close = df["close"]
    ind = indicators(df, vol_len, k_sigma, trend_len, stop_sigma, h_lunes)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_weekend = ind["is_weekend"].values
    cum_ret = ind["cum_ret_from_friday"].values
    thr_entry = ind["threshold_entry"].values
    thr_stop = ind["threshold_stop"].values
    friday_close = ind["friday_close"].values
    sma_trend = ind["sma_trend"].values
    is_monday_h = ind["is_monday_after_h"].values
    close_vals = close.values
    dow = df.index.dayofweek.values

    valid_base = (
        ~np.isnan(thr_entry)
        & ~np.isnan(sma_trend)
        & ~np.isnan(friday_close)
    )

    in_position = False
    traded_this_weekend = False
    current_weekend_id = None

    # Identificador de "fin de semana" = el viernes de referencia (friday_close
    # cambia de valor al llegar un nuevo viernes), usamos el indice del
    # friday_close para agrupar.
    friday_close_vals = ind["friday_close"].values

    for i in range(n):
        # Reset del flag "ya operado este fin de semana" cuando cambia el
        # valor de referencia del viernes (nuevo ciclo semanal) y no estamos
        # en posicion.
        if i == 0:
            current_weekend_id = friday_close_vals[i]
        else:
            if friday_close_vals[i] != current_weekend_id and not np.isnan(friday_close_vals[i]):
                current_weekend_id = friday_close_vals[i]
                traded_this_weekend = False

        if in_position:
            # condiciones de salida evaluadas con el cierre de la barra actual
            exit_signal = False
            if is_monday_h[i] and dow[i] == 0:
                exit_signal = True
            elif close_vals[i] >= friday_close_vals[i]:
                exit_signal = True
            elif valid_base[i] and cum_ret[i] < thr_stop[i]:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
            continue

        if not in_position and is_weekend[i] and not traded_this_weekend and valid_base[i]:
            if cum_ret[i] < thr_entry[i] and close_vals[i] > sma_trend[i]:
                entries.iloc[i] = True
                in_position = True
                traded_this_weekend = True

    return entries, exits