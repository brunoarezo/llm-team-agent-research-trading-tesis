import pandas as pd
import numpy as np

PARAM_SPACE = {
    "asia_end_hour": (5, 9, "int"),
    "compresion_n": (10, 40, "int"),
    "compresion_q": (0.6, 1.5, "float"),
    "tend_n": (10, 40, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, asia_end_hour, compresion_n, compresion_q, tend_n, stop_atr):
    idx = df.index
    hours = idx.hour
    dates = idx.normalize()

    is_asia = hours <= asia_end_hour
    is_entry_window = (hours >= 8) & (hours <= 13)

    df_tmp = pd.DataFrame(index=idx)
    df_tmp["date"] = dates
    df_tmp["high"] = df["high"]
    df_tmp["low"] = df["low"]
    df_tmp["close"] = df["close"]

    # rango asiatico por dia: high/low acumulados solo dentro de la ventana asiatica,
    # usando valores del dia actual (sin usar futuro: expanding dentro del grupo del dia,
    # pero solo cuenta si is_asia)
    asia_high = df_tmp["high"].where(is_asia)
    asia_low = df_tmp["low"].where(is_asia)

    grp = df_tmp["date"]
    # expanding max/min dentro de cada dia, solo acumulando barras asiaticas ya vistas
    asia_high_running = asia_high.groupby(grp).cummax()
    asia_low_running = asia_low.groupby(grp).cummin()
    # forward-fill dentro del dia para que las barras posteriores (fuera de asia)
    # conserven el ultimo valor conocido del rango asiatico (ya cerrado, no futuro)
    asia_high_running = asia_high_running.groupby(grp).ffill()
    asia_low_running = asia_low_running.groupby(grp).ffill()

    rango_asia_alto = asia_high_running
    rango_asia_bajo = asia_low_running
    amplitud = rango_asia_alto - rango_asia_bajo

    # amplitud diaria final (una por dia) para calcular la mediana historica de dias
    # anteriores. Tomamos, por dia, el ultimo valor de amplitud dentro de la ventana
    # asiatica (a partir de ahi la amplitud queda congelada por el ffill).
    amplitud_dia = amplitud.where(is_asia).groupby(grp).last()
    amplitud_dia = amplitud_dia.dropna()
    mediana_amplitud_dia = amplitud_dia.rolling(compresion_n, min_periods=compresion_n).median()
    # desplazar un dia: solo se conoce la mediana de dias ESTRICTAMENTE anteriores
    mediana_amplitud_dia_prev = mediana_amplitud_dia.shift(1)

    mediana_amplitud_map = mediana_amplitud_dia_prev.reindex(grp.values)
    mediana_amplitud_map.index = idx

    rango_comprimido = amplitud <= (compresion_q * mediana_amplitud_map)

    close = df["close"]
    sma_tend = close.rolling(tend_n, min_periods=tend_n).mean()
    sma_tend_prev = sma_tend.shift(tend_n)
    tendencia_alcista = sma_tend > sma_tend_prev

    # ATR(14)
    prev_close = close.shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    ruptura = (is_entry_window) & (close > rango_asia_alto)

    out = pd.DataFrame(index=idx)
    out["rango_asia_alto"] = rango_asia_alto
    out["rango_asia_bajo"] = rango_asia_bajo
    out["amplitud"] = amplitud
    out["mediana_amplitud_prev"] = mediana_amplitud_map
    out["rango_comprimido"] = rango_comprimido.astype(float)
    out["sma_tend"] = sma_tend
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["atr14"] = atr14
    out["ruptura"] = ruptura.astype(float)
    out["is_entry_window"] = is_entry_window.astype(float)
    out["is_asia"] = pd.Series(is_asia, index=idx).astype(float)

    return out


def generate_signals(df, asia_end_hour, compresion_n, compresion_q, tend_n, stop_atr):
    ind = indicators(df, asia_end_hour, compresion_n, compresion_q, tend_n, stop_atr)

    idx = df.index
    hours = idx.hour
    dates = idx.normalize()
    grp = pd.Series(dates, index=idx)

    rango_asia_alto = ind["rango_asia_alto"]
    rango_comprimido = ind["rango_comprimido"] > 0.5
    tendencia_alcista = ind["tendencia_alcista"] > 0.5
    ruptura = ind["ruptura"] > 0.5
    atr14 = ind["atr14"]

    condicion_entrada_barra = ruptura & rango_comprimido & tendencia_alcista

    # una sola entrada por dia: tomar la primera barra del dia que cumple la
    # condicion, y entrar en la SIGUIENTE barra (apertura de la barra siguiente)
    cond_df = pd.DataFrame({"date": grp, "cond": condicion_entrada_barra})
    cond_df["ya_disparado"] = cond_df.groupby("date")["cond"].cumsum()
    primera_condicion = condicion_entrada_barra & (cond_df["ya_disparado"] == 1)

    # la entrada real ocurre en la barra siguiente a la que cumplio la condicion
    entradas_raw = primera_condicion.shift(1).fillna(False)
    # no permitir entrar si la barra de entrada ya es de otro dia (cambio de dia
    # entre la señal y la ejecucion, poco probable con 1h pero por seguridad)
    mismo_dia = grp == grp.shift(1)
    entradas_raw = entradas_raw & mismo_dia

    # asegurar una unica entrada por dia (si por algun motivo se marcara mas de una)
    entradas_df = pd.DataFrame({"date": grp, "e": entradas_raw})
    entradas_cum = entradas_df.groupby("date")["e"].cumsum()
    entries = entradas_raw & (entradas_cum <= 1)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    hour_arr = hours.to_numpy()
    rango_alto_arr = rango_asia_alto.to_numpy()
    atr_arr = atr14.to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_price = np.nan
    ref_rango_alto = np.nan
    bars_held = 0
    hold_max = 8  # fijo (limite intradia razonable dentro de la ventana de 08:00-17:00)

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = close[i] < stop_price
            hit_eod = hour_arr[i] >= 17
            hit_maxhold = bars_held >= hold_max

            if hit_stop or hit_eod or hit_maxhold:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                bars_held = 0

        if (not in_position) and entries_arr[i]:
            if not np.isnan(atr_arr[i]) and not np.isnan(rango_alto_arr[i]):
                in_position = True
                entry_idx = i
                ref_rango_alto = rango_alto_arr[i]
                stop_price = ref_rango_alto - stop_atr * atr_arr[i]
                bars_held = 0
            else:
                entries_arr[i] = False

    entries_final = pd.Series(entries_arr, index=idx)
    exits_final = pd.Series(exits_arr, index=idx)

    return entries_final, exits_final