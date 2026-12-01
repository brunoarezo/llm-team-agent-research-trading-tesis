import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.0, 2.5, "float"),
    "clv_umbral": (0.5, 0.85, "float"),
    "hold": (4, 10, "int"),
}

# Piso duro de retencion del cierre: el optimizador no puede bajar de aqui.
_CLV_FLOOR = 0.58
# Horas de decision validas (mesa abierta en la barra de entrada siguiente).
_DECISION_HOURS = (8, 12, 16)


def _true_range(df):
    prev_close = df["close"].shift(1)
    hl = df["high"] - df["low"]
    hc = (df["high"] - prev_close).abs()
    lc = (df["low"] - prev_close).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    tr.iloc[0] = hl.iloc[0]
    return tr


def indicators(df, k_rango, clv_umbral, hold):
    hour = df.index.hour
    operable = hour != 0

    tr = _true_range(df)

    # Escala r: media de las 30 TR operables anteriores, sin solapar la barra
    # de decision (se calcula solo con el subconjunto de barras operables y
    # se desplaza una posicion dentro de ese subconjunto).
    tr_operable = tr[operable]
    r_operable = tr_operable.rolling(30, min_periods=30).mean().shift(1)
    r = r_operable.reindex(df.index)

    rng = df["high"] - df["low"]
    clv = (df["close"] - df["low"]) / rng
    clv = clv.where(rng > 0, 0.0)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["r"] = r
    out["clv"] = clv
    out["operable"] = operable.astype(float)
    return out


def generate_signals(df, k_rango, clv_umbral, hold):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ind = indicators(df, k_rango, clv_umbral, hold)
    tr = ind["tr"].to_numpy()
    r = ind["r"].to_numpy()
    clv = ind["clv"].to_numpy()

    hour = df.index.hour.to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    clv_eff = max(clv_umbral, _CLV_FLOOR)

    decision_hour_mask = np.isin(hour, _DECISION_HOURS)
    r_valid = ~np.isnan(r)
    raw_signal = (
        decision_hour_mask
        & r_valid
        & (tr >= k_rango * r)
        & (clv >= clv_eff)
    )

    hold_int = int(round(hold))

    i = 0
    while i < n:
        if raw_signal[i] and (i + 1) < n:
            decision_i = i
            entry_i = i + 1
            entries.iloc[entry_i] = True

            stop_level = low[decision_i] - 0.2 * r[decision_i]

            target = entry_i + hold_int
            while target < n and hour[target] == 0:
                target += 1
            hold_exit_idx = target

            exit_i = None
            t = entry_i
            while t < n:
                if t == hold_exit_idx:
                    exit_i = t
                    break
                if close[t] < stop_level:
                    k = t + 1
                    while k < n and hour[k] == 0:
                        k += 1
                    exit_i = k if k < n else None
                    break
                t += 1

            if exit_i is not None:
                exits.iloc[exit_i] = True
                i = exit_i + 1
            else:
                # Sin salida resuelta dentro del tramo de datos: no se abren
                # nuevas posiciones hasta el final (una sola a la vez).
                i = n
        else:
            i += 1

    return entries, exits