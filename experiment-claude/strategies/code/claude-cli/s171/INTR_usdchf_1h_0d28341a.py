import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_corte": (10, 18, "int"),      # hora (UTC) en la que se considera cerrada la ventana europea
    "ventana_horas": (3, 10, "int"),    # duración en horas de la ventana europea evaluada
    "vol_mult": (1.0, 3.0, "float"),    # múltiplo sobre la media de volumen de tics exigido
    "ultimas_n": (5, 40, "int"),        # nº de ventanas equivalentes previas para la media de volumen
    "hold_bars": (1, 12, "int"),        # barras máximas que se mantiene la posición
}


def _agregados_ventana(df, hora_corte, ventana_horas):
    """Calcula, por día, los agregados de la ventana europea ya cerrada
    (retorno, volumen de tics y open de apertura) y los mapea, causalmente,
    a la barra de entrada (la que sigue inmediatamente al cierre de la
    ventana, dentro del mismo día)."""
    idx = df.index
    hour = np.asarray(idx.hour)
    date = np.asarray(idx.date)

    hora_inicio = int(hora_corte - ventana_horas)
    if hora_inicio < 0:
        hora_inicio = hora_inicio % 24
    hora_cierre = int(hora_corte - 1) % 24
    hora_entrada = int(hora_corte) % 24

    aux = pd.DataFrame(
        {
            "date": date,
            "hour": hour,
            "open": df["open"].to_numpy(),
            "close": df["close"].to_numpy(),
            "volume": df["volume"].to_numpy(),
        },
        index=idx,
    )

    if hora_inicio <= hora_cierre:
        mask_ventana = (aux["hour"] >= hora_inicio) & (aux["hour"] <= hora_cierre)
    else:
        mask_ventana = (aux["hour"] >= hora_inicio) | (aux["hour"] <= hora_cierre)

    aux_v = aux.loc[mask_ventana]
    grp = aux_v.groupby("date", sort=True)

    open_ini = grp["open"].first()       # open de apertura de la ventana europea
    close_fin = grp["close"].last()      # close de la última barra ya cerrada de la ventana
    vol_sum = grp["volume"].sum()        # volumen de tics acumulado en la ventana

    ret_ventana_dia = close_fin / open_ini - 1.0
    # media de volumen de las 'ultimas_n' ventanas equivalentes, sin incluir el día actual
    vol_media_prev_dia = vol_sum.rolling(ultimas_n_dummy(), min_periods=1).mean() if False else None
    return aux, date, hour, hora_entrada, open_ini, close_fin, vol_sum, ret_ventana_dia


def indicators(df, hora_corte, ventana_horas, vol_mult, ultimas_n, hold_bars):
    idx = df.index
    hour = np.asarray(idx.hour)
    date = np.asarray(idx.date)

    hora_inicio = int(hora_corte - ventana_horas)
    if hora_inicio < 0:
        hora_inicio = hora_inicio % 24
    hora_cierre = int(hora_corte - 1) % 24
    hora_entrada = int(hora_corte) % 24

    aux = pd.DataFrame(
        {
            "date": date,
            "hour": hour,
            "open": df["open"].to_numpy(),
            "close": df["close"].to_numpy(),
            "volume": df["volume"].to_numpy(),
        },
        index=idx,
    )

    if hora_inicio <= hora_cierre:
        mask_ventana = (aux["hour"] >= hora_inicio) & (aux["hour"] <= hora_cierre)
    else:
        mask_ventana = (aux["hour"] >= hora_inicio) | (aux["hour"] <= hora_cierre)

    aux_v = aux.loc[mask_ventana]
    grp = aux_v.groupby("date", sort=True)

    open_ini = grp["open"].first()
    close_fin = grp["close"].last()
    vol_sum = grp["volume"].sum()

    ret_ventana_dia = close_fin / open_ini - 1.0
    # media causal: solo días anteriores al actual (shift(1) evita usar el día en curso)
    vol_media_prev_dia = vol_sum.rolling(ultimas_n, min_periods=ultimas_n).mean().shift(1)

    date_series = pd.Series(date, index=idx)
    en_entrada = hour == hora_entrada

    ret_map = date_series.map(ret_ventana_dia)
    vol_map = date_series.map(vol_sum)
    volmed_map = date_series.map(vol_media_prev_dia)
    openref_map = date_series.map(open_ini)

    ret_ventana = pd.Series(np.nan, index=idx)
    vol_ventana = pd.Series(np.nan, index=idx)
    vol_media_prev = pd.Series(np.nan, index=idx)
    open_ventana_ref = pd.Series(np.nan, index=idx)

    ret_ventana[en_entrada] = ret_map[en_entrada]
    vol_ventana[en_entrada] = vol_map[en_entrada]
    vol_media_prev[en_entrada] = volmed_map[en_entrada]
    open_ventana_ref[en_entrada] = openref_map[en_entrada]

    out = pd.DataFrame(
        {
            "ret_ventana": ret_ventana,
            "vol_ventana": vol_ventana,
            "vol_media_prev": vol_media_prev,
            "open_ventana_ref": open_ventana_ref,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_corte, ventana_horas, vol_mult, ultimas_n, hold_bars):
    ind = indicators(df, hora_corte, ventana_horas, vol_mult, ultimas_n, hold_bars)

    condicion = (
        (ind["ret_ventana"] < 0)
        & (ind["vol_ventana"] > vol_mult * ind["vol_media_prev"])
        & ind["ret_ventana"].notna()
        & ind["vol_media_prev"].notna()
    )
    entries = condicion.fillna(False)

    idx = df.index
    n = len(idx)
    pos_arr = np.arange(n)

    entry_pos = pd.Series(np.where(entries.to_numpy(), pos_arr, np.nan), index=idx)
    entry_pos_ffill = entry_pos.ffill()
    bars_since_entry = pd.Series(pos_arr, index=idx) - entry_pos_ffill

    ref_level = pd.Series(
        np.where(entries.to_numpy(), ind["open_ventana_ref"].to_numpy(), np.nan), index=idx
    )
    ref_level_ffill = ref_level.ffill()

    dentro_holding = (bars_since_entry >= 1) & (bars_since_entry <= hold_bars)
    exit_por_nivel = dentro_holding & (df["close"] >= ref_level_ffill)
    exit_por_tiempo = bars_since_entry == hold_bars

    exits = (exit_por_nivel | exit_por_tiempo).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits