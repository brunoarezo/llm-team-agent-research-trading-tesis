import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_entry": (18, 22, "int"),
    "h_m": (16, 20, "int"),
    "thr": (0.1, 1.5, "float"),
    "vol_n": (20, 220, "int"),
}


def indicators(df, h_entry, h_m, thr, vol_n):
    close = df["close"]
    open_ = df["open"]
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    # Retornos log de cierre a cierre, usados SOLO de forma causal (shift(1)
    # antes del rolling) para que ninguna barra del dia en curso entre en s.
    logret = np.log(close / close.shift(1))
    s_raw = logret.shift(1).rolling(vol_n, min_periods=vol_n).std()

    is_h16 = (hour == 16)
    is_hm = (hour == h_m)

    # O_dia: open de la barra de hora 16, conocido desde esa barra en
    # adelante. Se propaga hacia DELANTE (ffill) dentro de cada jornada,
    # nunca hacia atras.
    O_dia_raw = open_.where(is_h16)
    O_dia = O_dia_raw.groupby(date).ffill()

    # s: valor de volatilidad fijado en la barra de hora 16 (ya calculado
    # solo con barras cerradas previas), propagado hacia delante dentro
    # de la jornada.
    s_h16_raw = s_raw.where(is_h16)
    s_dia = s_h16_raw.groupby(date).ffill()

    # R_m: se fija unicamente en la barra de hora h_m (momento en que se
    # conoce) y se propaga hacia delante dentro de la jornada para poder
    # evaluarlo en la barra de hora h_entry, posterior.
    R_m_raw = (close / O_dia - 1).where(is_hm)
    R_m = R_m_raw.groupby(date).ffill()

    n_m = h_m - 14
    thr_level = thr * s_dia * np.sqrt(n_m)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour.values
    out["O_dia"] = O_dia
    out["s_dia"] = s_dia
    out["R_m"] = R_m
    out["n_m"] = n_m
    out["thr_level"] = thr_level
    out["close_over_O"] = close / O_dia - 1
    return out


def generate_signals(df, h_entry, h_m, thr, vol_n):
    idx = df.index
    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    if h_m >= h_entry:
        return entries, exits

    ind = indicators(df, h_entry=h_entry, h_m=h_m, thr=thr, vol_n=vol_n)
    close = df["close"]
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    is_h16 = (hour == 16)
    is_hm = (hour == h_m)
    is_entry_hour = (hour == h_entry)
    is_h22 = (hour == 22)

    has_h16 = is_h16.groupby(date).transform("any")
    has_hm = is_hm.groupby(date).transform("any")
    has_entry_hour = is_entry_hour.groupby(date).transform("any")

    cond_R = (ind["R_m"] >= ind["thr_level"]).fillna(False)
    cond_close = (close > ind["O_dia"]).fillna(False)

    entry_signal = (
        is_entry_hour
        & has_h16
        & has_hm
        & has_entry_hour
        & cond_R
        & cond_close
    )
    entries = entry_signal.fillna(False)

    # Salida: hora 22 de la misma jornada; si no existiera, ultima barra
    # disponible de esa jornada con hora >= 20. Estas marcas se apoyan
    # solo en la estructura horaria del indice (conocida de antemano),
    # no en precios futuros.
    has_h22 = is_h22.groupby(date).transform("any")
    ge20 = hour >= 20
    no_h22 = ~has_h22

    candidate_hours = hour.where(ge20 & no_h22)
    max_hour_per_day = candidate_hours.groupby(date).transform("max")
    fallback_exit = ge20 & no_h22 & (hour == max_hour_per_day)

    exit_signal = (is_h22 & has_h22) | fallback_exit
    exits = exit_signal.fillna(False)

    return entries, exits