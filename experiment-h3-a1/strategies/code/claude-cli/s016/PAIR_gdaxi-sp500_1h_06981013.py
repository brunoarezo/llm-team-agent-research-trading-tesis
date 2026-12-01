import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (0.3, 2.5, "float"),
    "umbral_stop": (1.5, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop):
    # df_a = gdaxi, df_b = sp500. Alineamos ambos marcos al mismo índice
    # horario para evitar cualquier desajuste de forma entre series.
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    hour = pd.Series(idx.hour, index=idx)

    is_anchor = hour == 20   # cierre de la barra ancla (20:00 UTC día anterior)
    is_ref = hour == 6       # primera barra europea ya cerrada (06:00 UTC)

    # Anclas: se propagan hacia adelante (ffill = solo pasado) desde el
    # último cierre de las 20:00 UTC disponible.
    anchor_a = log_a.where(is_anchor).ffill()
    anchor_b = log_b.where(is_anchor).ffill()

    ret_a_running = log_a - anchor_a
    ret_b_running = log_b - anchor_b
    spread_running = ret_a_running - ret_b_running

    # Valor de referencia del spread materializado a las 06:00 UTC.
    spread_ref_raw = spread_running.where(is_ref)
    daily_spread = spread_ref_raw.dropna()

    # Desviación típica sobre las últimas `ventana` observaciones diarias
    # (solo días con ambas series presentes), estrictamente causal.
    daily_std = daily_spread.rolling(window=ventana, min_periods=ventana).std()

    # Se propagan hacia adelante los últimos valores diarios conocidos
    # sobre el índice horario completo (solo información pasada).
    spread_ref_full = spread_ref_raw.ffill()
    std_full = daily_std.reindex(idx).ffill()

    entry_threshold = umbral_entrada * std_full
    stop_threshold = umbral_stop * std_full

    out = pd.DataFrame(index=idx)
    out["ret_gdaxi_running"] = ret_a_running
    out["ret_sp500_running"] = ret_b_running
    out["spread_running"] = spread_running
    out["spread_ref_0600"] = spread_ref_full
    out["std_spread"] = std_full
    out["entry_threshold"] = entry_threshold
    out["stop_threshold"] = stop_threshold
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_stop):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop)
    idx = ind.index
    hour = pd.Series(idx.hour, index=idx)

    in_window = (hour >= 7) & (hour <= 15)
    at_entry_hour = hour == 7
    at_exit_hour = hour == 15

    std_ok = ind["std_spread"].notna() & (ind["std_spread"] > 0)
    ref_ok = ind["spread_ref_0600"].notna()
    running_ok = ind["spread_running"].notna() & std_ok

    # Entrada: se ejecuta en la apertura de la barra de las 07:00 UTC,
    # usando el spread ya materializado a las 06:00 UTC.
    raw_entrada_largo = (
        at_entry_hour & std_ok & ref_ok
        & (ind["spread_ref_0600"] < -ind["entry_threshold"])
    )
    raw_entrada_corto = (
        at_entry_hour & std_ok & ref_ok
        & (ind["spread_ref_0600"] > ind["entry_threshold"])
    )

    # Salida: cierre forzado a las 15:00 UTC, o antes si el spread vivo
    # cruza cero, o stop si se amplía más allá del umbral de stop.
    raw_salida_largo = in_window & running_ok & (
        at_exit_hour
        | (ind["spread_running"] >= 0)
        | (ind["spread_running"] <= -ind["stop_threshold"])
    )
    raw_salida_corto = in_window & running_ok & (
        at_exit_hour
        | (ind["spread_running"] <= 0)
        | (ind["spread_running"] >= ind["stop_threshold"])
    )

    entradas_largo = raw_entrada_largo.fillna(False)
    entradas_corto = (raw_entrada_corto & ~entradas_largo).fillna(False)

    salidas_largo = (
        raw_salida_largo & ~entradas_largo & ~entradas_corto
    ).fillna(False)
    salidas_corto = (
        raw_salida_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo
    ).fillna(False)

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False).astype(bool)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False).astype(bool)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False).astype(bool)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto