import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),
    "umbral_ret": (-0.005, 0.005, "float"),
    "hold_bars": (2, 12, "int"),
    "take_r": (0.002, 0.02, "float"),
    "dias_max": (1, 3, "int"),
}


def _dias_entrada(dias_max):
    # 1 -> {martes}, 2 -> {martes, miercoles}, 3 -> {lunes, martes, miercoles}
    base = [1, 2, 0]  # martes, miercoles, lunes (orden de prioridad)
    return set(base[:dias_max])


def indicators(df, hora_entrada, umbral_ret, hold_bars, take_r, dias_max):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Retorno de la jornada previa completa, calculado por barra diaria y
    # llevado hacia adelante sin usar información futura: para cada fecha
    # calendario usamos el cierre del último bar de ese día previo, conocido
    # ya que la jornada quedó cerrada.
    date = pd.Series(idx.date, index=idx)
    daily_close = df["close"].groupby(date).last()
    daily_ret = daily_close.pct_change()
    # Retorno de la jornada previa completa (shift(1) sobre serie diaria,
    # sin mirar al futuro: el valor de un día solo depende de días anteriores)
    prev_day_ret_by_date = daily_ret.shift(1)
    prev_day_ret = date.map(prev_day_ret_by_date)
    prev_day_ret.index = idx

    dias_entrada = _dias_entrada(dias_max)
    dow_en_set = dow.isin(dias_entrada).astype(float)
    hora_ok = (hour == hora_entrada).astype(float)
    filtro_direccion = (prev_day_ret < umbral_ret).astype(float)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow.astype(float)
    out["hour"] = hour.astype(float)
    out["prev_day_ret"] = prev_day_ret
    out["dow_en_dias_entrada"] = dow_en_set
    out["hora_coincide"] = hora_ok
    out["filtro_direccion_ok"] = filtro_direccion
    out["senal_entrada_cruda"] = dow_en_set * hora_ok * filtro_direccion
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars, take_r, dias_max):
    ind = indicators(df, hora_entrada, umbral_ret, hold_bars, take_r, dias_max)
    n = len(df)

    entries_raw = ind["senal_entrada_cruda"] > 0.5
    entries = entries_raw.copy()
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    entries_arr = entries_raw.values
    exits_arr = np.zeros(n, dtype=bool)
    entries_final = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_price = close[i]
                bars_in_trade = 0
                entries_final[i] = True
        else:
            bars_in_trade += 1
            ret_acum = (close[i] - entry_price) / entry_price
            if bars_in_trade >= hold_bars or ret_acum >= take_r:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits