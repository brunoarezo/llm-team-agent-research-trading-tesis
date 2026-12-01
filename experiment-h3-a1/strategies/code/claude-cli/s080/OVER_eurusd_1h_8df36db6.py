import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (18, 23, "int"),     # hora UTC del cierre de la sesión americana (entrada)
    "hora_apertura": (4, 9, "int"),     # hora UTC de apertura europea (salida natural)
    "ret_max": (-0.003, 0.003, "float"),  # umbral del retorno de la sesión diurna previa
    "hold_max": (8, 30, "int"),         # barras máximas en posición si falta la barra de apertura
}


def indicators(df, hora_cierre, hora_apertura, ret_max, hold_max):
    """
    Valores continuos intermedios:
      - hour: hora UTC de cada barra
      - weekday: día de la semana (0=lunes ... 4=viernes)
      - session_open_price: último precio de cierre observado en la barra de
        hora_apertura, propagado hacia adelante (ffill, sin usar datos futuros)
      - daytime_return: retorno acumulado desde la última barra de hora_apertura
        hasta la barra actual (retorno de la sesión diurna, causal)
    """
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    weekday = pd.Series(idx.dayofweek, index=idx)

    is_apertura_bar = hour == hora_apertura
    # precio de cierre en la barra de apertura, propagado solo hacia adelante
    session_open_price = df["close"].where(is_apertura_bar).ffill()
    daytime_return = df["close"] / session_open_price - 1.0

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["weekday"] = weekday
    out["session_open_price"] = session_open_price
    out["daytime_return"] = daytime_return
    return out


def generate_signals(df, hora_cierre, hora_apertura, ret_max, hold_max):
    ind = indicators(df, hora_cierre, hora_apertura, ret_max, hold_max)
    hour = ind["hour"]
    weekday = ind["weekday"]
    daytime_return = ind["daytime_return"]

    # candidatas a entrada: barra del cierre americano
    is_cierre_bar = hour == hora_cierre
    # excluir viernes: evita mantener la posición durante el hueco de fin de semana
    not_friday = weekday != 4
    # retorno de la sesión diurna ya cerrada, negativo o por debajo del umbral
    return_ok = (daytime_return < ret_max).fillna(False)

    entries_raw = (is_cierre_bar & not_friday & return_ok).fillna(False)

    # candidatas a salida natural: barra de apertura europea del día siguiente
    exits_raw = (hour == hora_apertura).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_raw_vals = entries_raw.values
    exits_raw_vals = exits_raw.values

    in_position = False
    entry_i = -1

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_i = i
        else:
            if exits_raw_vals[i]:
                exits.iat[i] = True
                in_position = False
                entry_i = -1
            elif (i - entry_i) >= hold_max:
                # salida forzada: falta la barra de apertura dentro del horizonte permitido
                exits.iat[i] = True
                in_position = False
                entry_i = -1

    return entries, exits