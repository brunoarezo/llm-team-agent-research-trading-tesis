import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "k_mov_sigma": (0.1, 1.5, "float"),
    "pos_rango_min": (0.3, 0.9, "float"),
    "barras_antes_cierre": (4, 14, "int"),
    "vent_sigma": (20, 120, "int"),
}

# Sesión regular asumida: 09:30 - 16:00 (26 barras de 15min).
_OPEN_MIN = 9 * 60 + 30     # 570
_CLOSE_MIN = 16 * 60        # 960
_BAR_MIN = 15
_EXIT_K = 2  # la salida siempre es la barra -2, independiente del parámetro


def _session_building_blocks(df, vent_sigma):
    """Calcula, de forma causal (solo con datos hasta la barra actual),
    todas las piezas intradía necesarias: fecha de sesión, hora del día,
    retorno de la barra, ret_dia, pos_rango, n y sigma_barra."""
    idx = df.index
    date_key = pd.Series(idx.date, index=idx)
    minutes = pd.Series(idx.hour * 60 + idx.minute, index=idx)

    grp = date_key

    # hora de apertura de la sesión (primer bar del día) -> validez de sesión regular
    first_minute = minutes.groupby(grp).transform("first")
    valid_open_time = (first_minute == _OPEN_MIN)

    # apertura del primer bar del día (precio), broadcast causal: es un valor ya
    # observado (el primer bar ya ocurrió) para toda barra posterior del mismo día
    first_open_price = df["open"].groupby(grp).transform("first")

    # contador de barras transcurridas desde el inicio de la sesión (causal)
    n = df.groupby(grp).cumcount() + 1

    # retorno log acumulado del día hasta la barra actual (solo pasado+presente)
    ret_dia = np.log(df["close"] / first_open_price)

    # rango acumulado desde el inicio de la sesión hasta la barra actual (causal)
    running_high = df["high"].groupby(grp).cummax()
    running_low = df["low"].groupby(grp).cummin()
    rango = (running_high - running_low).replace(0.0, np.nan)
    pos_rango = (df["close"] - running_low) / rango

    # retorno log de barra dentro del día (NaN en la primera barra de cada día)
    logclose = np.log(df["close"])
    bar_ret = logclose - logclose.groupby(grp).shift(1)

    # sigma por sesión completa (std de los retornos de barra de ESE día)
    daily_std = bar_ret.groupby(grp).std()

    # sigma_barra para el día d: media de daily_std de los vent_sigma días
    # PREVIOS (shift(1) excluye el propio día, que aún está incompleto
    # durante la sesión) -> estrictamente histórico, sin fuga de datos.
    sigma_prev_by_date = (
        daily_std.shift(1).rolling(vent_sigma, min_periods=vent_sigma).mean()
    )
    sigma_barra = grp.map(sigma_prev_by_date)
    sigma_barra = pd.Series(sigma_barra.values, index=idx)

    return {
        "date_key": date_key,
        "minutes": minutes,
        "valid_open_time": valid_open_time,
        "n": n,
        "ret_dia": ret_dia,
        "pos_rango": pos_rango,
        "sigma_barra": sigma_barra,
    }


def indicators(df, k_mov_sigma, pos_rango_min, barras_antes_cierre, vent_sigma):
    b = _session_building_blocks(df, vent_sigma)
    n = b["n"]
    ret_dia = b["ret_dia"]
    sigma_barra = b["sigma_barra"]
    pos_rango = b["pos_rango"]
    minutes = b["minutes"]

    denom = sigma_barra * np.sqrt(n)
    ret_norm = ret_dia / denom.replace(0.0, np.nan)

    decision_target = _CLOSE_MIN - barras_antes_cierre * _BAR_MIN
    exit_target = _CLOSE_MIN - _EXIT_K * _BAR_MIN
    es_barra_decision = (minutes == decision_target) & b["valid_open_time"]
    es_barra_salida = (minutes == exit_target) & b["valid_open_time"]

    out = pd.DataFrame(index=df.index)
    out["n_bars_sesion"] = n
    out["ret_dia"] = ret_dia
    out["sigma_barra"] = sigma_barra
    out["ret_norm"] = ret_norm
    out["pos_rango"] = pos_rango
    out["es_barra_decision"] = es_barra_decision.astype(float)
    out["es_barra_salida"] = es_barra_salida.astype(float)
    out["umbral_k"] = float(k_mov_sigma)
    out["umbral_pos_rango"] = float(pos_rango_min)
    return out


def generate_signals(df, k_mov_sigma, pos_rango_min, barras_antes_cierre, vent_sigma):
    ind = indicators(df, k_mov_sigma, pos_rango_min, barras_antes_cierre, vent_sigma)

    ret_dia = ind["ret_dia"]
    sigma_barra = ind["sigma_barra"]
    ret_norm = ind["ret_norm"]
    pos_rango = ind["pos_rango"]
    es_decision = ind["es_barra_decision"] > 0.5
    es_salida = ind["es_barra_salida"] > 0.5

    cond_sigma_valida = sigma_barra.notna() & (sigma_barra > 0)
    cond_mov = (ret_dia > 0) & (ret_norm >= k_mov_sigma)
    cond_pos = pos_rango >= pos_rango_min

    entries = (es_decision & cond_mov & cond_pos & cond_sigma_valida).fillna(False)
    exits = es_salida.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits