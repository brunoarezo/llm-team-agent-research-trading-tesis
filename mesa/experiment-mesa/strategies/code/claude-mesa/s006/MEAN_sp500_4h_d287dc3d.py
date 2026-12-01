import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_ret": (2, 15, "int"),
    "z_entry": (0.8, 2.5, "float"),
    "w_ctx": (60, 300, "int"),
    "w_exit_ma": (5, 30, "int"),
    "hold_max": (20, 90, "int"),
}


def indicators(df, k_ret, z_entry, w_ctx, w_exit_ma, hold_max):
    close = df["close"]

    # Retorno de k_ret barras
    r_k = close / close.shift(k_ret) - 1.0

    # Desviacion tipica de r_k sobre 500 barras CERRADAS, calculada hasta
    # i-1 (shift(1) evita cualquier mirada a la barra actual).
    s_k = r_k.rolling(window=500, min_periods=500).std().shift(1)

    # Umbral de caida tipificado con la dispersion de su propio horizonte
    drop_threshold = -z_entry * s_k

    # Media de contexto (agregado central, no un rango de otra ventana)
    ctx_ma = close.rolling(window=w_ctx, min_periods=w_ctx).mean()

    # Media de salida (canal corto)
    exit_ma = close.rolling(window=w_exit_ma, min_periods=w_exit_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["r_k"] = r_k
    out["s_k"] = s_k
    out["drop_threshold"] = drop_threshold
    out["ctx_ma"] = ctx_ma
    out["exit_ma"] = exit_ma
    out["is_midnight"] = (df.index.hour == 0)
    return out


def generate_signals(df, k_ret, z_entry, w_ctx, w_exit_ma, hold_max):
    ind = indicators(df, k_ret, z_entry, w_ctx, w_exit_ma, hold_max)

    close = df["close"]
    r_k = ind["r_k"]
    drop_threshold = ind["drop_threshold"]
    ctx_ma = ind["ctx_ma"]
    exit_ma = ind["exit_ma"]
    is_midnight = ind["is_midnight"]

    # Condicion de entrada "en bruto": caida tipificada + precio sobre
    # la media larga de contexto. Valida solo con datos hasta la barra i.
    raw_entry_cond = (r_k < drop_threshold) & (close > ctx_ma)
    raw_entry_cond = raw_entry_cond.fillna(False)

    # No se abre posicion en barras de hora 00:00 (la re-evaluacion en la
    # barra siguiente surge naturalmente porque la condicion se vuelve a
    # calcular, sin arrastrar memoria, en esa barra de 04:00).
    raw_entry_cond = raw_entry_cond & (~is_midnight)

    raw_exit_cond = (close >= exit_ma).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = raw_entry_cond.to_numpy()
    exit_cond_arr = raw_exit_cond.to_numpy()
    midnight_arr = is_midnight.to_numpy()

    in_position = False
    entry_idx = -1
    pending_exit = False  # salida debida pero retrasada por ser barra 00:00

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                pending_exit = False
            continue

        # Estamos en posicion: la salida NO se evalua en la propia barra
        # de entrada, empieza a evaluarse desde la siguiente.
        bars_held = i - entry_idx
        if bars_held < 1:
            continue

        if pending_exit:
            # Habia una salida pendiente de una barra 00:00; se ejecuta
            # ahora al cierre de esta barra (la de las 04:00), salvo que
            # esta barra tambien sea medianoche (no deberia ocurrir con
            # datos de 4h, pero se protege igualmente).
            if midnight_arr[i]:
                continue
            exits[i] = True
            in_position = False
            pending_exit = False
            continue

        due_ma_exit = bool(exit_cond_arr[i])
        due_time_exit = bars_held >= hold_max
        due = due_ma_exit or due_time_exit

        if due:
            if midnight_arr[i]:
                pending_exit = True
            else:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits