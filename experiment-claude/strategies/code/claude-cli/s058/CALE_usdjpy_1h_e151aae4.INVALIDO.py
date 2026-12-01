import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (0.3, 2.5, "float"),
    "ventana_vol": (20, 90, "int"),
    "hold_bars": (2, 10, "int"),
    "hora_entrada": (0, 8, "int"),
}


def _session_ids(df):
    # Identificador de sesión diaria (fecha calendario de cada barra)
    return df.index.normalize()


def _monday_return_and_zscore(df, ventana_vol):
    """
    Para cada barra, calcula:
      - mon_ret: retorno del lunes (close lunes / close viernes previo - 1),
        disponible desde que el lunes cerró (última barra del lunes) en adelante.
      - mon_ret_z: ese retorno normalizado por la desviación estándar de los
        retornos diarios de las 'ventana_vol' sesiones previas al lunes en
        cuestión (sin usar el propio lunes ni nada posterior).
    Todo se construye a nivel diario y luego se reindexa hacia adelante
    (ffill) sobre las barras intradía, sin nunca mirar hacia el futuro.
    """
    dias = _session_ids(df)
    close = df["close"]

    daily_close = close.groupby(dias).last()
    daily_close.index = pd.to_datetime(daily_close.index)

    # Retorno diario close-a-close (cierre de hoy vs cierre de la sesión previa)
    daily_ret = daily_close.pct_change()

    # Volatilidad diaria histórica (solo pasado, shift(1) evita usar el retorno del propio día)
    daily_vol = daily_ret.shift(1).rolling(ventana_vol, min_periods=max(5, ventana_vol // 3)).std()

    dow = daily_close.index.dayofweek  # lunes = 0
    is_monday = dow == 0

    mon_ret_daily = pd.Series(np.nan, index=daily_close.index)
    mon_ret_daily[is_monday] = daily_ret[is_monday]

    mon_ret_z_daily = pd.Series(np.nan, index=daily_close.index)
    mon_ret_z_daily[is_monday] = mon_ret_daily[is_monday] / daily_vol[is_monday]

    return daily_close.index, mon_ret_daily, mon_ret_z_daily


def _map_daily_to_bars(df, daily_index, values_daily):
    """
    Traslada una serie diaria (indexada por fecha del lunes) a las barras
    intradía, colocando el valor únicamente a partir de la PRIMERA barra
    posterior al cierre de esa sesión de lunes (es decir, desde el martes
    en adelante), usando merge_asof con dirección backward para no mirar
    al futuro dentro del propio lunes.
    """
    dias = _session_ids(df)
    s = pd.Series(np.nan, index=df.index)

    valid = values_daily.dropna()
    if valid.empty:
        return s

    # Para cada barra, buscamos el último "lunes" cuyo cierre ya pasó
    # (es decir, dia_barra > dia_lunes), y le asignamos su valor.
    bar_days = pd.Series(dias.values, index=df.index)
    monday_days = pd.Series(valid.index, index=range(len(valid)))

    # merge_asof requiere orden y arrays ordenados; ambos ya lo están.
    tmp = pd.DataFrame({"bar_day": bar_days.values}, index=df.index)
    lut = pd.DataFrame({"mon_day": valid.index, "val": valid.values}).sort_values("mon_day")

    merged = pd.merge_asof(
        tmp.reset_index().sort_values("bar_day"),
        lut,
        left_on="bar_day",
        right_on="mon_day",
        direction="backward",
    ).set_index(tmp.reset_index().columns[0])

    merged = merged.sort_index()
    result = merged["val"]
    # Solo válido si la barra es estrictamente posterior al día del lunes
    # (esto excluye las propias barras del lunes, dejando el valor disponible
    # a partir del martes)
    result = result.where(bar_days.reindex(result.index).values > merged["mon_day"].values, np.nan)
    result.index = df.index
    return result


def indicators(df, umbral_ret, ventana_vol, hold_bars, hora_entrada):
    daily_index, mon_ret_daily, mon_ret_z_daily = _monday_return_and_zscore(df, ventana_vol)

    mon_ret_bar = _map_daily_to_bars(df, daily_index, mon_ret_daily)
    mon_ret_z_bar = _map_daily_to_bars(df, daily_index, mon_ret_z_daily)

    dias = _session_ids(df)
    dow = dias.dayofweek
    hour = df.index.hour

    is_tuesday = pd.Series(dow == 1, index=df.index)
    is_entry_hour = pd.Series(hour == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["mon_ret"] = mon_ret_bar
    out["mon_ret_z"] = mon_ret_z_bar
    out["is_tuesday"] = is_tuesday.astype(float)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    return out


def generate_signals(df, umbral_ret, ventana_vol, hold_bars, hora_entrada):
    ind = indicators(df, umbral_ret, ventana_vol, hold_bars, hora_entrada)

    dias = _session_ids(df)
    dow = dias.dayofweek
    hour = df.index.hour

    is_tuesday = dow == 1
    is_entry_hour = hour == hora_entrada

    lunes_debil = (ind["mon_ret"] < 0) & (ind["mon_ret_z"] < -umbral_ret)

    entries = pd.Series(is_tuesday & is_entry_hour & lunes_debil.fillna(False).values, index=df.index)
    entries = entries.fillna(False)

    # Salida: tras hold_bars barras desde la entrada, o al cierre del martes
    # (última barra cuyo día de semana es martes), lo que ocurra antes.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    is_tuesday_arr = is_tuesday
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        # cierre del martes: última barra consecutiva con is_tuesday==True
        # desde 'pos' en adelante
        end_of_tuesday = pos
        j = pos
        while j < n and is_tuesday_arr[j]:
            end_of_tuesday = j
            j += 1

        exit_by_time = pos + hold_bars
        exit_pos = min(exit_by_time, end_of_tuesday)
        exit_pos = min(exit_pos, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits