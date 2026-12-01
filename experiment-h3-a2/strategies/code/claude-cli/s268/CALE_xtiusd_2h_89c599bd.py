import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),        # 0=lunes ... 4=viernes (foco martes/miercoles)
    "hora_entrada": (0, 22, "int"),      # hora del dia (se ajusta a la hora de barra mas cercana)
    "ret_lookback": (2, 20, "int"),      # barras cerradas para el retorno de arranque semanal
    "hold_bars": (1, 15, "int"),         # barras que se mantiene la posicion como maximo
    "take_atr_mult": (0.5, 5.0, "float"),# take profit en multiplos de ATR(20)
}


def indicators(df, dia_entrada, hora_entrada, ret_lookback, hold_bars, take_atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    ret_lb = int(round(ret_lookback))
    ret_lb = max(ret_lb, 1)

    # Retorno acumulado usando SOLO barras ya cerradas antes de la barra actual:
    # close_prev es el cierre de la barra anterior (ultima cerrada), y lo comparamos
    # contra el cierre de ret_lb barras cerradas antes de esa.
    close_prev = close.shift(1)
    close_prev_lb = close.shift(1 + ret_lb)
    ret_cum = close_prev / close_prev_lb - 1

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["atr20_prev"] = atr20.shift(1)
    out["ret_cum"] = ret_cum
    out["dayofweek"] = df.index.dayofweek.values
    out["hour"] = df.index.hour.values
    return out


def generate_signals(df, dia_entrada, hora_entrada, ret_lookback, hold_bars, take_atr_mult):
    ind = indicators(df, dia_entrada, hora_entrada, ret_lookback, hold_bars, take_atr_mult)

    dow_arr = ind["dayofweek"].values
    hour_arr = ind["hour"].values
    ret_arr = ind["ret_cum"].values
    atr_prev_arr = ind["atr20_prev"].values  # ATR de la ultima barra cerrada antes de la entrada

    open_arr = df["open"].values
    close_arr = df["close"].values
    n = len(df)

    # Dia objetivo: se fuerza a un dia habil valido (0=lunes .. 4=viernes)
    dia_valido = int(round(dia_entrada)) % 5

    # La hora objetivo se ajusta a la hora de barra realmente presente en los datos,
    # para que el parametro siempre pueda disparar señales independientemente de
    # como esten alineadas las barras del timeframe de 2h.
    horas_disponibles = sorted(set(int(h) for h in hour_arr))
    hora_pedida = int(round(hora_entrada))
    if len(horas_disponibles) > 0:
        hora_valida = min(horas_disponibles, key=lambda h: abs(h - hora_pedida))
    else:
        hora_valida = hora_pedida

    hold = max(int(round(hold_bars)), 1)
    take_mult = float(take_atr_mult)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_take_level = np.nan  # retorno objetivo (en fraccion) para tomar ganancias
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            current_ret = close_arr[i] / entry_price - 1.0

            hit_take = (not np.isnan(entry_take_level)) and (current_ret >= entry_take_level)
            hit_hold = bars_in_trade >= hold

            if hit_take or hit_hold:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_take_level = np.nan
                bars_in_trade = 0
            continue

        atr_ref = atr_prev_arr[i]
        ret_ref = ret_arr[i]

        cond_dia = dow_arr[i] == dia_valido
        cond_hora = hour_arr[i] == hora_valida
        cond_ret = (not np.isnan(ret_ref)) and (ret_ref < 0.0)
        cond_atr = not np.isnan(atr_ref)

        if cond_dia and cond_hora and cond_ret and cond_atr:
            entries.iat[i] = True
            in_position = True
            entry_price = open_arr[i]
            entry_take_level = take_mult * (atr_ref / entry_price) if entry_price != 0 else np.inf
            bars_in_trade = 0

    return entries, exits