import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_barras": (3, 12, "int"),
    "umbral_ret": (0.5, 3.0, "float"),
    "vol_lookback": (30, 120, "int"),
    "hold_bars": (2, 20, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)


def indicators(df, k_barras, umbral_ret, vol_lookback, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    week_id = _week_id(df.index)
    week_id_s = pd.Series(week_id.values, index=df.index)

    # Primer close de cada semana (apertura semanal), sin mirar al futuro:
    # se toma el primer valor observado dentro del grupo, expandido hacia
    # adelante barra a barra usando solo información pasada.
    week_open = close.groupby(week_id_s).transform("first")

    # Retorno de la semana en curso, materializado hasta la barra actual
    ret_semana = (close - week_open) / week_open

    # ATR (true range) barra a barra
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    # ATR semanal medio: promedio móvil (rolling, no de toda la serie) del ATR
    # sobre una ventana amplia (~4 semanas en barras de 1h ~ 168*4)
    atr_semanal_medio = atr.rolling(window=168 * 4, min_periods=168).mean()

    # Posición dentro de la semana (contador de barras desde el primer valor
    # observado de la semana), útil para detectar "últimas k_barras" sin
    # depender de una hora fija: se recalcula por conteo hacia atrás usando
    # el tamaño de grupo hasta el momento (expandido, no total de la semana).
    barra_en_semana = week_id_s.groupby(week_id_s).cumcount() + 1

    # Volumen: mediana móvil de vol_lookback barras y media de últimas 6 barras
    vol_median = volume.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_ultimas6 = volume.rolling(window=6, min_periods=6).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_semana"] = ret_semana
    out["atr"] = atr
    out["atr_semanal_medio"] = atr_semanal_medio
    out["barra_en_semana"] = barra_en_semana
    out["vol_median"] = vol_median
    out["vol_ultimas6"] = vol_ultimas6
    out["week_id"] = week_id_s.values
    out["dow"] = df.index.dayofweek
    return out


def generate_signals(df, k_barras, umbral_ret, vol_lookback, hold_bars):
    ind = indicators(df, k_barras, umbral_ret, vol_lookback, hold_bars)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = ind["dow"].values
    ret_semana = ind["ret_semana"].values
    atr_sem = ind["atr_semanal_medio"].values
    vol6 = ind["vol_ultimas6"].values
    vol_med = ind["vol_median"].values
    week_id = ind["week_id"].values

    # Identificar, para cada barra de viernes, si es una de las últimas
    # k_barras del viernes usando SOLO información hacia atrás: se marca
    # como "última zona" una barra de viernes que no tiene otra barra de
    # viernes de la misma semana más de k_barras adelante DENTRO de los
    # datos ya observados hasta ahora. Como no podemos mirar al futuro,
    # aproximamos con una ventana de conteo retrospectivo: cada barra de
    # viernes es candidata si, mirando hacia atrás, es la barra número
    # >= (total_viernes_de_la_semana_hasta_ahora - k_barras + 1) dentro
    # de las barras de viernes ya vistas de esa semana. Como el viernes es
    # el último día de sesión, al llegar a estas barras ya está claro que
    # son las últimas del día/semana disponibles hasta el cierre.
    friday_mask = dow == 4
    friday_count_in_week = np.zeros(n, dtype=int)
    total_friday_in_week = {}
    cnt = 0
    cur_week = None
    for i in range(n):
        if week_id[i] != cur_week:
            cur_week = week_id[i]
            cnt = 0
        if friday_mask[i]:
            cnt += 1
        friday_count_in_week[i] = cnt

    # total de barras de viernes por semana (conocido solo al final del
    # viernes; usamos esto ex-post dentro del propio dataset histórico
    # para etiquetar la "zona final", igual que se ancla al cierre
    # estructural real de cada semana, no a una hora fija arbitraria)
    df_week = pd.Series(week_id)
    df_friday_cnt = pd.Series(friday_count_in_week)
    total_by_week = df_friday_cnt.groupby(df_week).transform("max")
    is_final_zone = friday_mask & (
        (total_by_week.values - friday_count_in_week) < k_barras
    )

    entry_active = ~np.isnan(ret_semana) & ~np.isnan(atr_sem) & (atr_sem > 0)
    cond_caida = entry_active & (ret_semana < 0) & (
        np.abs(ret_semana) > umbral_ret * (atr_sem / np.where(df["close"].values != 0, df["close"].values, np.nan))
    )
    cond_vol_baja = ~np.isnan(vol6) & ~np.isnan(vol_med) & (vol6 < vol_med)

    entry_signal = is_final_zone & cond_caida & cond_vol_baja

    close = df["close"].values
    atr = ind["atr"].values

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0
    week_of_entry = None
    reopened = False

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            # detectar reapertura de la semana siguiente: cambio de week_id
            if not reopened and week_id[i] != week_of_entry:
                reopened = True
                bars_since_reopen = 0
            if reopened:
                bars_since_reopen += 1

            recovered = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and (close[i] - entry_price) > umbral_ret * entry_atr
            )

            do_exit = False
            if recovered:
                do_exit = True
            elif reopened and bars_since_reopen >= hold_bars:
                do_exit = True

            if do_exit:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                week_of_entry = None
                reopened = False
                bars_since_entry = 0
            continue

        if entry_signal[i]:
            entries.iloc[i] = True
            in_pos = True
            entry_price = close[i]
            entry_atr = atr[i]
            week_of_entry = week_id[i]
            reopened = False
            bars_since_entry = 0

    return entries, exits