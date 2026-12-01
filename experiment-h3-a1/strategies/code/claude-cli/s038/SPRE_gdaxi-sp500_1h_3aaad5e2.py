import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_sesiones": (20, 80, "int"),     # nº de sesiones (reaperturas) usadas para sigma_d y la mediana de |rn_spx|
    "umbral_entrada": (0.5, 2.0, "float"),   # k: |dz_entry| requerido para abrir
    "umbral_objetivo": (0.1, 0.6, "float"),  # nivel de dz_live que activa la salida por objetivo
    "umbral_stop": (1.5, 4.5, "float"),      # nivel de dz_live que activa el stop
}


def _sesiones_base(df_a, df_b):
    """Construye, de forma estrictamente causal, las piezas comunes a ambas
    funciones: barra de reapertura, cierre alemán previo, rn_dax, rn_spx y d."""
    idx = df_a.index
    hour_s = pd.Series(idx.hour, index=idx)
    date_s = pd.Series(idx.normalize(), index=idx)

    close_a = df_a["close"].astype(float)  # gdaxi
    close_b = df_b["close"].astype(float)  # sp500

    # barra de reapertura europea: PRIMERA barra del día con hora servidor >= 7
    reopen_candidate = (hour_s >= 7).astype(int)
    cum_reopen = reopen_candidate.groupby(date_s).cumsum()
    is_reopen = (reopen_candidate == 1) & (cum_reopen == 1)

    # cierre del contado alemán: ÚLTIMA barra del día con hora servidor < 16
    close_mask = hour_s < 16
    daily_close_a = close_a.where(close_mask).groupby(date_s).last()
    daily_close_b = close_b.where(close_mask).groupby(date_s).last()

    # cierre de la sesión PREVIA (shift sobre la serie diaria, no sobre calendario:
    # así saltamos fines de semana/festivos sin usar nada del futuro)
    prev_close_a_daily = daily_close_a.shift(1)
    prev_close_b_daily = daily_close_b.shift(1)

    prev_close_a = date_s.map(prev_close_a_daily)
    prev_close_b = date_s.map(prev_close_b_daily)

    # movimiento nocturno del sp500: cierre de la barra INMEDIATAMENTE ANTERIOR
    # a la reapertura (ya cerrada, por tanto pasado) frente al cierre alemán previo
    close_b_prev_bar = close_b.shift(1)
    rn_spx_full = np.log(close_b_prev_bar) - np.log(prev_close_b)

    # hueco del dax: cierre de la propia barra de reapertura frente al cierre alemán previo
    rn_dax_full = np.log(close_a) - np.log(prev_close_a)

    d_full = rn_dax_full - rn_spx_full

    return idx, hour_s, date_s, is_reopen, rn_spx_full, rn_dax_full, d_full


def indicators(df_a, df_b, ventana_sesiones, umbral_entrada, umbral_objetivo, umbral_stop):
    idx, hour_s, date_s, is_reopen, rn_spx_full, rn_dax_full, d_full = _sesiones_base(df_a, df_b)

    # serie compacta de valores por sesión (una fila por reapertura), conservando su timestamp real
    d_session = d_full.where(is_reopen).dropna()
    rn_spx_session = rn_spx_full.where(is_reopen).dropna()

    min_p = max(5, ventana_sesiones // 2)
    # shift(1) ANTES de rolling: sigma_d y la mediana de la sesión t solo ven sesiones t-1, t-2, ...
    sigma_d_sesion = d_session.shift(1).rolling(window=ventana_sesiones, min_periods=min_p).std()
    med_absrnspx_sesion = rn_spx_session.abs().shift(1).rolling(window=ventana_sesiones, min_periods=min_p).median()

    # se reinsertan solo en los timestamps de reapertura; el resto queda NaN
    sigma_d_reopen = sigma_d_sesion.reindex(idx)
    med_absrnspx_reopen = med_absrnspx_sesion.reindex(idx)

    eligible = hour_s >= 7  # desde la reapertura hasta el resto del día

    # se "congela" el valor calculado EN la reapertura y se arrastra hacia
    # adelante (ffill, nunca bfill) para poder recalcular dz sobre precio vivo
    # más tarde el mismo día sin volver a mirar estadísticos futuros
    sigma_d_dia = sigma_d_reopen.where(is_reopen).groupby(date_s).ffill().where(eligible)
    med_absrnspx_dia = med_absrnspx_reopen.where(is_reopen).groupby(date_s).ffill().where(eligible)

    dz_entry = (d_full / sigma_d_reopen).where(is_reopen)
    dz_live = (d_full / sigma_d_dia).where(eligible)
    filtro_mag = (rn_spx_full.abs() > med_absrnspx_dia).where(eligible)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour_s
    out["is_reopen"] = is_reopen
    out["rn_spx"] = rn_spx_full
    out["rn_dax"] = rn_dax_full
    out["d"] = d_full
    out["sigma_d"] = sigma_d_dia
    out["dz_entry"] = dz_entry
    out["dz_live"] = dz_live
    out["filtro_mag"] = filtro_mag
    return out


def generate_signals(df_a, df_b, ventana_sesiones, umbral_entrada, umbral_objetivo, umbral_stop):
    ind = indicators(df_a, df_b, ventana_sesiones, umbral_entrada, umbral_objetivo, umbral_stop)
    idx = df_a.index
    hour_s = ind["hour"]
    date_s = pd.Series(idx.normalize(), index=idx)
    is_reopen = ind["is_reopen"]
    dz_entry = ind["dz_entry"]
    dz_live = ind["dz_live"]
    filtro_mag = ind["filtro_mag"].fillna(False).astype(bool)

    cond_valida = is_reopen & filtro_mag & dz_entry.notna()

    # dz > 0: DAX ha subido más de lo que el S&P justificó de noche -> spread caro -> corto spread
    entrada_corto = cond_valida & (dz_entry > umbral_entrada)
    # dz < 0: DAX se ha quedado corto frente al recorrido nocturno -> spread barato -> largo spread
    entrada_largo = cond_valida & (dz_entry < -umbral_entrada) & (~entrada_corto)

    # tipo de operación del día (1 largo, -1 corto, 0 nada), fijado en la reapertura
    # y arrastrado hacia adelante SOLO dentro de ese mismo día (ffill, causal)
    entry_type = pd.Series(0.0, index=idx)
    entry_type[entrada_largo] = 1.0
    entry_type[entrada_corto] = -1.0
    entry_type_dia = entry_type.where(is_reopen).groupby(date_s).ffill()
    eligible = hour_s >= 7
    entry_type_dia = entry_type_dia.where(eligible)

    estuvo_largo = entry_type_dia == 1.0
    estuvo_corto = entry_type_dia == -1.0

    post_entrada = eligible & (~is_reopen)  # barras posteriores a la propia barra de reapertura
    cierre_forzoso = hour_s == 12

    objetivo_largo = dz_live >= -umbral_objetivo
    stop_largo = dz_live <= -umbral_stop
    objetivo_corto = dz_live <= umbral_objetivo
    stop_corto = dz_live >= umbral_stop

    salidas_largo = post_entrada & estuvo_largo & (objetivo_largo | stop_largo | cierre_forzoso)
    salidas_corto = post_entrada & estuvo_corto & (objetivo_corto | stop_corto | cierre_forzoso)

    entradas_largo = entrada_largo.fillna(False).astype(bool)
    entradas_corto = entrada_corto.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    # guardas de exclusividad (por construcción ya no deberían solaparse)
    solapa_entrada = entradas_largo & entradas_corto
    if solapa_entrada.any():
        entradas_corto = entradas_corto & (~solapa_entrada)
    solapa_salida = salidas_largo & salidas_corto
    if solapa_salida.any():
        salidas_corto = salidas_corto & (~solapa_salida)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto