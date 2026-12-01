import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_gap": (0.5, 3.0, "float"),
    "n_sigma": (10, 40, "int"),
    "percentil_vol": (0.0, 0.95, "float"),
    "stop_sigma": (0.5, 4.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_gap, n_sigma, percentil_vol, stop_sigma):
    sess = _session_id(df.index)

    first_open = df.groupby(sess)["open"].transform("first")
    last_close = df.groupby(sess)["close"].transform("last")
    first_close = df.groupby(sess)["close"].transform("first")
    first_vol = df.groupby(sess)["volume"].transform("first")

    is_first_bar = sess != sess.shift(1)
    is_last_bar = sess != sess.shift(-1)

    # cierre de la sesión anterior, disponible solo desde la primera barra
    # de la sesión actual en adelante (no usa información futura: es el
    # último cierre conocido de una sesión ya completada)
    session_last_close_series = last_close.where(is_last_bar)
    prev_session_close = session_last_close_series.shift(1).ffill()

    # gap logarítmico definido en la primera barra de cada sesión
    gap = np.log(first_open / prev_session_close)
    gap = gap.where(is_first_bar)

    # retorno cierre-a-cierre de sesión (solo en la última barra de cada
    # sesión, usando el cierre de la sesión anterior a esa)
    session_ret = np.log(last_close / prev_session_close)
    session_ret_at_last = session_ret.where(is_last_bar)
    # sigma_d: desviación de los retornos de sesión de las últimas n_sigma
    # sesiones, calculada solo con sesiones ya cerradas (shift antes de
    # rolling evita usar la sesión en curso)
    session_ret_completed = session_ret_at_last.ffill().shift(1)
    sigma_d = session_ret_completed.rolling(n_sigma, min_periods=n_sigma).std()

    # volumen de la primera barra vs percentil histórico de primeras barras
    # de las últimas 60 sesiones (excluyendo la sesión actual)
    first_vol_at_first = first_vol.where(is_first_bar)
    first_vol_ffill = first_vol_at_first.ffill().shift(1)
    vol_threshold = first_vol_ffill.rolling(60, min_periods=10).quantile(percentil_vol)

    close_above_open = first_close > first_open

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["sigma_d"] = sigma_d
    out["prev_session_close"] = prev_session_close
    out["first_close_above_open"] = close_above_open.where(is_first_bar)
    out["first_bar_volume"] = first_vol_at_first
    out["vol_threshold"] = vol_threshold
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["stop_level"] = df["close"] - stop_sigma * sigma_d.ffill()
    out["umbral_gap_line"] = -umbral_gap * sigma_d
    return out


def generate_signals(df, umbral_gap, n_sigma, percentil_vol, stop_sigma):
    ind = indicators(df, umbral_gap, n_sigma, percentil_vol, stop_sigma)
    sess = _session_id(df.index)

    is_first_bar = ind["is_first_bar"]
    is_last_bar = ind["is_last_bar"]

    gap_condition = ind["gap"] <= -umbral_gap * ind["sigma_d"]
    absorption_condition = ind["first_close_above_open"].fillna(False)
    vol_condition = ind["first_bar_volume"] >= ind["vol_threshold"]
    vol_condition = vol_condition | ind["vol_threshold"].isna()

    raw_entry = (
        is_first_bar
        & gap_condition.fillna(False)
        & absorption_condition
        & vol_condition
        & ind["sigma_d"].notna()
    )

    entries = raw_entry.copy()
    entries[:] = False
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    prev_close_target = np.nan
    current_sess = None

    sess_values = sess.values
    idx = df.index

    for i in range(len(df)):
        s = sess_values[i]

        if in_position and s != current_sess:
            # cambio de sesión: forzar cierre en la barra anterior (última
            # de la sesión previa) ya fue manejado abajo; aquí solo reset
            in_position = False

        if not in_position and raw_entry.iloc[i]:
            entries.iloc[i] = True
            in_position = True
            current_sess = s
            entry_price = df["close"].iloc[i]
            sd = ind["sigma_d"].iloc[i]
            stop_price = entry_price - stop_sigma * sd
            prev_close_target = ind["prev_session_close"].iloc[i]
            # si es también la última barra de la sesión (sesión de 1 barra), cerrar ya
            if is_last_bar.iloc[i]:
                exits.iloc[i] = True
                in_position = False
            continue

        if in_position and s == current_sess:
            price = df["close"].iloc[i]
            low = df["low"].iloc[i]
            hit_stop = low <= stop_price
            hit_gap_close = df["high"].iloc[i] >= prev_close_target
            end_of_session = is_last_bar.iloc[i]
            if hit_stop or hit_gap_close or end_of_session:
                exits.iloc[i] = True
                in_position = False

    return entries, exits