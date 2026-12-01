import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_sem": (0, 2, "int"),          # 0=lunes, 1=martes, 2=miercoles (margen de exploracion)
    "hora_entrada": (0, 23, "int"),    # hora del dia (hora de la barra) en la que se evalua la entrada
    "ret_min": (0.001, 0.05, "float"), # magnitud minima de retorno negativo de la sesion previa completa
    "hold_bars": (2, 48, "int"),       # barras de permanencia maxima / ventana para el nivel de resistencia previo
}


def indicators(df, dia_sem, hora_entrada, ret_min, hold_bars):
    close = df["close"]
    high = df["high"]

    # Retorno close-to-close de cada sesion diaria completa (solo con datos ya cerrados de ese dia)
    daily_close = close.resample("1D").last().dropna()
    daily_ret = daily_close.pct_change()

    # Al posicionarnos en el dia d, la "sesion completa anterior" es la sesion d-1,
    # cuyo retorno ya quedo fijado al cerrar el dia d-1 (antes de cualquier barra del dia d).
    prev_session_ret_daily = daily_ret.shift(1)

    # Se traslada el valor diario a la grilla horaria: cada barra del dia d recibe
    # el retorno ya cerrado de la sesion d-1 (nunca informacion del propio dia d).
    prev_day_ret = prev_session_ret_daily.reindex(df.index.normalize())
    prev_day_ret.index = df.index

    hold_bars_i = int(hold_bars)
    # Maximo de las 'hold_bars' barras PREVIAS a la barra actual (excluye la barra actual)
    pre_entry_max = high.rolling(window=hold_bars_i, min_periods=hold_bars_i).max().shift(1)

    dow_hour_match = (
        (df.index.dayofweek == int(dia_sem)) & (df.index.hour == int(hora_entrada))
    ).astype(float)

    weak_prior_session = (prev_day_ret < -ret_min).astype(float)

    out = pd.DataFrame(index=df.index)
    out["prev_day_ret"] = prev_day_ret
    out["pre_entry_max"] = pre_entry_max
    out["dow_hour_match"] = dow_hour_match
    out["weak_prior_session"] = weak_prior_session
    return out


def generate_signals(df, dia_sem, hora_entrada, ret_min, hold_bars):
    ind = indicators(df, dia_sem, hora_entrada, ret_min, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    prev_day_ret = ind["prev_day_ret"]
    pre_entry_max = ind["pre_entry_max"]

    dow = df.index.dayofweek
    hour = df.index.hour

    cond = (
        (dow == int(dia_sem))
        & (hour == int(hora_entrada))
        & prev_day_ret.notna()
        & (prev_day_ret < -ret_min)
        & pre_entry_max.notna()
    )

    entry_positions = np.where(cond.to_numpy())[0]

    high = df["high"].to_numpy()
    level_arr = pre_entry_max.to_numpy()
    hold_bars_i = int(hold_bars)

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue  # evita solapar operaciones
        if pos + 1 >= n:
            continue

        level = level_arr[pos]
        target_exit = min(pos + hold_bars_i, n - 1)

        exit_pos = target_exit
        for j in range(pos + 1, target_exit + 1):
            if high[j] >= level:
                exit_pos = j
                break

        entries.iloc[pos] = True
        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits