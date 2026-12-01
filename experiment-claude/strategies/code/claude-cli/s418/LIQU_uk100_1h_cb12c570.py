import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),
    "umbral_debilidad": (-2.0, -0.25, "float"),
    "ventana_vol": (100, 750, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_entrada, umbral_debilidad, ventana_vol, hold_bars):
    close = df["close"]
    idx = df.index

    is_friday = idx.dayofweek == 4
    is_thursday = idx.dayofweek == 3

    # Marca el cierre de la última barra de cada jueves (ya materializado).
    thursday_close = close.where(is_thursday)
    # Propaga hacia adelante el último cierre del jueves hasta el resto de la semana.
    last_thursday_close = thursday_close.ffill()
    # Evita arrastrar el cierre de jueves de semanas anteriores dentro del propio jueves.
    last_thursday_close = last_thursday_close.shift(1)

    # Retorno de la sesión del viernes respecto al cierre del jueves, con datos ya cerrados.
    friday_session_return = (close / last_thursday_close) - 1.0

    # Desviación típica de esos retornos de sesión, usando solo barras cerradas previas.
    session_return_vol = friday_session_return.rolling(
        window=ventana_vol, min_periods=ventana_vol
    ).std()
    # La propia barra no debe entrar en su umbral de referencia: se usa la vol hasta la barra anterior.
    session_return_vol_prev = session_return_vol.shift(1)

    weakness_score = friday_session_return / session_return_vol_prev

    out = pd.DataFrame(index=idx)
    out["last_thursday_close"] = last_thursday_close
    out["friday_session_return"] = friday_session_return
    out["session_return_vol_prev"] = session_return_vol_prev
    out["weakness_score"] = weakness_score
    out["is_friday"] = is_friday
    out["hour_match"] = idx.hour == hora_entrada
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, ventana_vol, hold_bars):
    ind = indicators(df, hora_entrada, umbral_debilidad, ventana_vol, hold_bars)
    close = df["close"]
    n = len(df)

    entry_condition = (
        ind["is_friday"]
        & ind["hour_match"]
        & (ind["weakness_score"] <= umbral_debilidad)
        & ind["weakness_score"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entry_condition.to_numpy())
    thursday_close_arr = ind["last_thursday_close"].to_numpy()
    close_arr = close.to_numpy()

    in_position_until = -1  # índice hasta el cual ya hay una posición abierta (evita solapar)

    for pos in entry_positions:
        if pos <= in_position_until:
            # Ya hay una posición abierta que cubre esta barra; no reabrir.
            continue

        entries.iloc[pos] = True
        ref_close = thursday_close_arr[pos]

        exit_pos = None
        max_hold_pos = min(pos + hold_bars, n - 1)
        # Busca salida anticipada si el cierre recupera el cierre del jueves de referencia.
        for j in range(pos + 1, max_hold_pos + 1):
            if not np.isnan(ref_close) and close_arr[j] >= ref_close:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = max_hold_pos

        exits.iloc[exit_pos] = True
        in_position_until = exit_pos

    return entries, exits