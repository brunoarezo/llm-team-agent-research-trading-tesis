import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "hora_salida": (10, 20, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_n": (7, 28, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_entrada, hora_salida, stop_atr, atr_n):
    idx = df.index
    dow = idx.dayofweek  # lunes=0 ... viernes=4
    hour = idx.hour

    atr = _atr(df, atr_n)

    # Retorno acumulado lunes->miercoles: close del ultimo cierre disponible
    # de la semana en curso hasta el miercoles, comparado con el open del lunes.
    # Se calcula de forma causal usando el año-semana ISO como agrupador.
    week_id = idx.isocalendar().week.astype(int) + idx.isocalendar().year.astype(int) * 100

    week_open = df["open"].groupby(week_id).transform("first")
    ret_acum = (df["close"] - week_open) / week_open

    # Solo es valido el dato de ret_acum en barras de miercoles (dow==2) en adelante;
    # para usarlo el jueves necesitamos el ultimo valor observado hasta el cierre del miercoles.
    is_wed_or_later = dow >= 2
    ret_valid = ret_acum.where(is_wed_or_later)
    # Propaga hacia adelante (causal, sin mirar futuro) el ultimo ret_acum conocido
    # de miercoles, para disponer de el en las barras del jueves.
    ret_lun_mier = ret_valid.ffill()

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["dow"] = dow
    out["hour"] = hour
    out["week_id"] = week_id
    out["ret_lun_mier"] = ret_lun_mier
    return out


def generate_signals(df, hora_entrada, hora_salida, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, hora_salida, stop_atr, atr_n)

    dow = ind["dow"]
    hour = ind["hour"]
    ret_lun_mier = ind["ret_lun_mier"]
    atr = ind["atr"]

    is_thursday = dow == 3
    is_friday = dow == 4

    entry_bar = is_thursday & (hour == hora_entrada)
    exit_bar = is_friday & (hour == hora_salida)

    # Retorno lunes-miercoles ya cerrado (evaluado sobre el valor propagado
    # hasta el cierre del miercoles, disponible causalmente en la barra del jueves)
    cond_ret_negativo = ret_lun_mier < 0

    entries = entry_bar & cond_ret_negativo & atr.notna()

    n = len(df)
    close = df["close"].values
    entries_arr = entries.values
    exit_bar_arr = exit_bar.values
    atr_arr = atr.values

    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = close[i]
            a = atr_arr[i]
            stop_price = entry_price - stop_atr * a if not np.isnan(a) else -np.inf
            continue

        if in_position:
            hit_stop = close[i] < stop_price
            hit_time = exit_bar_arr[i]
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan

    exits = pd.Series(exits, index=df.index)
    entries = entries.fillna(False)

    return entries, exits