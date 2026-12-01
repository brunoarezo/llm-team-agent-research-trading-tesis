import numpy as np
import pandas as pd

PARAM_SPACE = {
    "clv_min": (0.30, 0.85, "float"),
    "z_min": (0.10, 1.00, "float"),
    "hold_s": (1, 5, "int"),
}

_VENTANA_Z = 40  # ventana de estandarizacion FIJA en 40 sesiones (no es parametro)
_ATR_N = 20      # ventana FIJA del ATR de 4h usado para el stop (no es parametro)
_STOP_MULT = 2.0  # multiplo FIJO de ATR para el stop (no es parametro)


def indicators(df, clv_min, z_min, hold_s):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    hour = df.index.hour
    is_h16 = pd.Series(hour == 16, index=df.index)
    is_h20 = pd.Series(hour == 20, index=df.index)

    # --- magnitud de la barra matinal (hora 16) ---
    r = (close - open_) / open_
    r_morning = r.where(is_h16).dropna()  # solo valores de barras de hora 16, en orden cronologico
    mean40 = r_morning.shift(1).rolling(_VENTANA_Z, min_periods=_VENTANA_Z).mean()
    std40 = r_morning.shift(1).rolling(_VENTANA_Z, min_periods=_VENTANA_Z).std()
    z_morning = (r_morning - mean40) / std40
    z = z_morning.reindex(df.index)

    # --- textura de la barra matinal (clv) ---
    rng = high - low
    clv_raw = pd.Series(np.where(rng.values > 0, (close - low) / rng.replace(0, np.nan), np.nan), index=df.index)
    clv_manana = clv_raw.where(is_h16)

    # --- ATR20 de 4h (para el stop de riesgo), sin lookahead ---
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()

    # --- id de sesion: numero ordinal de la barra de hora 16 a la que pertenece ---
    session_id = is_h16.cumsum()

    out = pd.DataFrame(index=df.index)
    out["r_manana"] = r.where(is_h16)
    out["z"] = z
    out["clv_manana"] = clv_manana
    out["atr20"] = atr20
    out["session_id"] = session_id
    out["is_h16"] = is_h16
    out["is_h20"] = is_h20
    out["session_objetivo"] = session_id + hold_s  # expone el efecto continuo de hold_s
    return out


def generate_signals(df, clv_min, z_min, hold_s):
    ind = indicators(df, clv_min, z_min, hold_s)

    is_h16 = ind["is_h16"].to_numpy()
    is_h20 = ind["is_h20"].to_numpy()
    is_operable = is_h16 | is_h20
    z = ind["z"].to_numpy()
    clv = ind["clv_manana"].to_numpy()
    atr20 = ind["atr20"].to_numpy()
    session_id = ind["session_id"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry = (
        is_h16
        & ~np.isnan(z) & ~np.isnan(clv)
        & (z >= z_min)
        & (clv >= clv_min)
    )

    # Solo se opera sobre barras "operables" (hora 16 y hora 20). Las barras de
    # las 00:00 quedan fuera de esta lista, con lo que cualquier orden que
    # caería ahi se traslada automaticamente a la barra operable siguiente.
    op_idx = np.nonzero(is_operable)[0]
    n_op = len(op_idx)
    if n_op == 0:
        return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)

    pos_to_k = {int(p): i for i, p in enumerate(op_idx)}
    session_to_k = {}
    for i, p in enumerate(op_idx):
        if is_h16[p]:
            session_to_k[int(session_id[p])] = i

    in_position = False
    entry_price = 0.0
    frozen_atr = 0.0
    target_session = None

    k = 0
    while k < n_op:
        pos = op_idx[k]

        if not in_position:
            if raw_entry[pos] and k + 1 < n_op:
                next_pos = op_idx[k + 1]
                entries[next_pos] = True
                entry_price = df["open"].iloc[next_pos]
                frozen_atr = atr20[pos]
                target_session = int(session_id[pos]) + hold_s
                in_position = True
                k = k + 1  # avanzar a la barra de ejecucion de la entrada
                continue
            else:
                k += 1
                continue
        else:
            # Determinar el limite de busqueda: la barra objetivo por tiempo,
            # o el final de la serie si esa sesion no existe todavia.
            target_k = session_to_k.get(target_session, n_op)

            risk_exit_k = None
            for m in range(k, min(target_k, n_op)):
                pos_m = op_idx[m]
                if np.isnan(frozen_atr):
                    continue
                if close[pos_m] <= entry_price - _STOP_MULT * frozen_atr:
                    if m + 1 < n_op:
                        risk_exit_k = m + 1
                    else:
                        risk_exit_k = None
                    break

            if risk_exit_k is not None:
                exit_pos = op_idx[risk_exit_k]
                exits[exit_pos] = True
                in_position = False
                k = risk_exit_k
                continue
            else:
                if target_k < n_op:
                    exit_pos = op_idx[target_k]
                    exits[exit_pos] = True
                    in_position = False
                    k = target_k
                    continue
                else:
                    # Ni el stop se activo ni llego la sesion objetivo dentro
                    # de los datos disponibles: la posicion queda abierta.
                    k = n_op
                    continue

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)