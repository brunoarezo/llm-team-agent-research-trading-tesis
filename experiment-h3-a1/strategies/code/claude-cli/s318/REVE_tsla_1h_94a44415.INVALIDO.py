import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_atr_dia": (0.5, 2.5, "float"),
    "q_vol_mult": (1.1, 3.0, "float"),
    "h_barras_salida": (1, 3, "int"),
    "t_atr_profit": (0.5, 3.0, "float"),
    "s_atr_stop": (0.5, 3.0, "float"),
}

BARRAS_POR_SESION = 7


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, k_atr_dia, q_vol_mult, h_barras_salida, t_atr_profit, s_atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    sesion = _session_id(df.index)
    pos_en_sesion = sesion.groupby(sesion).cumcount()
    tam_sesion = sesion.groupby(sesion).transform("size")
    es_ultima_barra = (pos_en_sesion == (tam_sesion - 1))

    open_sesion = open_.groupby(sesion).transform("first")

    dia_ant = close.shift(1)
    high_ant = high.shift(1)
    low_ant = low.shift(1)
    tr = pd.concat([
        (high - low),
        (high - dia_ant).abs(),
        (low - dia_ant).abs(),
    ], axis=1).max(axis=1)

    dias = sesion.drop_duplicates()
    tr_diario = tr.groupby(sesion).sum()
    atr14_diario = tr_diario.rolling(14, min_periods=14).mean().shift(1)
    atr14 = sesion.map(atr14_diario)

    ret_dia = (close - open_sesion) / open_sesion

    ret_ultima_barra = (close - open_.shift(1)) / open_.shift(1)
    ret_ultima_barra = close.pct_change(1)

    close_2_atras = close.shift(2)
    ret_ultimas_2 = (close - close_2_atras) / close_2_atras
    ret_hasta_2_atras = (close_2_atras - open_sesion) / open_sesion

    slot = pos_en_sesion
    vol_slot_promedio = pd.Series(index=df.index, dtype=float)
    df_tmp = pd.DataFrame({"volume": volume, "slot": slot, "sesion": sesion.values})
    vol_por_dia_slot = df_tmp.pivot_table(index="sesion", columns="slot", values="volume", aggfunc="first")
    vol_media_slot_20 = vol_por_dia_slot.rolling(20, min_periods=5).mean().shift(1)

    vol_slot_avg_vals = []
    for i in range(len(df)):
        s = sesion.iloc[i]
        sl = slot.iloc[i]
        try:
            vol_slot_avg_vals.append(vol_media_slot_20.loc[s, sl])
        except KeyError:
            vol_slot_avg_vals.append(np.nan)
    vol_slot_avg = pd.Series(vol_slot_avg_vals, index=df.index)

    ratio_volumen = volume / vol_slot_avg

    umbral_caida = -k_atr_dia * (atr14 / open_sesion)
    frac_caida_reciente = np.where(
        ret_dia.abs() > 1e-12,
        (ret_dia - ret_hasta_2_atras) / ret_dia,
        0.0,
    )
    frac_caida_reciente = pd.Series(frac_caida_reciente, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["es_ultima_barra"] = es_ultima_barra
    out["ret_dia"] = ret_dia
    out["umbral_caida"] = umbral_caida
    out["ret_ultima_barra"] = ret_ultima_barra
    out["ret_ultimas_2"] = ret_ultimas_2
    out["frac_caida_reciente"] = frac_caida_reciente
    out["ratio_volumen"] = ratio_volumen
    out["atr14"] = atr14
    out["pos_en_sesion"] = pos_en_sesion
    out["low_sesion_min"] = low.groupby(sesion).cummin()
    return out


def generate_signals(df, k_atr_dia, q_vol_mult, h_barras_salida, t_atr_profit, s_atr_stop):
    ind = indicators(df, k_atr_dia, q_vol_mult, h_barras_salida, t_atr_profit, s_atr_stop)
    close = df["close"]
    low = df["low"]

    cond_ultima = ind["es_ultima_barra"]
    cond_caida_fuerte = ind["ret_dia"] < ind["umbral_caida"]
    cond_acelera = (ind["ret_ultima_barra"] < 0) & (ind["frac_caida_reciente"] > 0.5)
    cond_volumen = ind["ratio_volumen"] > q_vol_mult

    entries = (cond_ultima & cond_caida_fuerte & cond_acelera & cond_volumen).fillna(False)

    sesion = _session_id(df.index)
    pos_en_sesion = ind["pos_en_sesion"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_list = np.where(entries.values)[0]
    sesiones_arr = sesion.values
    atr_arr = ind["atr14"].values
    low_sesion_min_arr = ind["low_sesion_min"].values
    close_arr = close.values
    low_arr = low.values

    for i in entry_idx_list:
        entry_price = close_arr[i]
        atr_val = atr_arr[i]
        stop_ref_low = low_sesion_min_arr[i]
        if np.isnan(atr_val):
            continue

        sesion_entrada = sesiones_arr[i]
        j = i + 1
        barras_en_sesion_siguiente = 0
        sesion_siguiente_vista = None
        exit_done = False

        while j < n:
            if sesiones_arr[j] != sesion_entrada:
                if sesion_siguiente_vista is None:
                    sesion_siguiente_vista = sesiones_arr[j]
                if sesiones_arr[j] == sesion_siguiente_vista:
                    barras_en_sesion_siguiente += 1

            precio_j = close_arr[j]

            if precio_j >= entry_price + t_atr_profit * atr_val:
                exits.iloc[j] = True
                exit_done = True
                break

            if precio_j < stop_ref_low - s_atr_stop * atr_val:
                exits.iloc[j] = True
                exit_done = True
                break

            if sesion_siguiente_vista is not None and barras_en_sesion_siguiente >= h_barras_salida:
                exits.iloc[j] = True
                exit_done = True
                break

            j += 1

        if not exit_done and j < n:
            exits.iloc[min(j, n - 1)] = True
        elif not exit_done and n > 0:
            exits.iloc[n - 1] = True

    return entries, exits