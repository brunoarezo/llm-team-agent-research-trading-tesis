import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_caida": (0.4, 1.8, "float"),
    "d_desacel": (0.15, 0.65, "float"),
    "hold": (26, 38, "int"),
}

N_TRAMO = 4  # longitud del tramo, congelada por construccion, no es parametro libre


def indicators(df, k_caida, d_desacel, hold):
    close = df["close"]

    ret = close.pct_change()
    vol20 = ret.rolling(20).std()

    d1 = close.shift(1) - close  # descenso de la barra actual (t vs t-1)
    down = (d1 > 0).astype(float)

    racha4 = down.rolling(N_TRAMO).sum()
    tramo_completo = racha4 == N_TRAMO

    caida_acum = close.shift(N_TRAMO) - close
    umbral_caida = k_caida * vol20 * close * np.sqrt(N_TRAMO)

    d_t = d1
    d_t1 = d1.shift(1)
    d_t2 = d1.shift(2)
    d_t3 = d1.shift(3)
    media_ref = (d_t1 + d_t2 + d_t3) / 3.0
    umbral_desacel = d_desacel * media_ref

    out = pd.DataFrame(index=df.index)
    out["d1"] = d1
    out["racha4"] = racha4
    out["caida_acum"] = caida_acum
    out["umbral_caida"] = umbral_caida
    out["media_ref"] = media_ref
    out["d_t"] = d_t
    out["umbral_desacel"] = umbral_desacel
    out["tramo_completo"] = tramo_completo.astype(float)
    out["vol20"] = vol20

    return out


def generate_signals(df, k_caida, d_desacel, hold):
    ind = indicators(df, k_caida, d_desacel, hold)

    tramo_completo = ind["tramo_completo"] == 1.0
    cond_profundidad = ind["caida_acum"] >= ind["umbral_caida"]
    cond_forma = ind["d_t"] <= ind["umbral_desacel"]

    valid = ind["vol20"].notna() & ind["media_ref"].notna() & ind["caida_acum"].notna()

    raw_signal = tramo_completo & cond_profundidad & cond_forma & valid
    raw_signal = raw_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    minute_of_day = df.index.hour * 60 + df.index.minute
    is_midnight = minute_of_day == 0

    def next_operable_pos(pos):
        p = pos
        while p < n and is_midnight[p]:
            p += 1
        return p if p < n else None

    in_position = False
    exit_pos = None

    for i in range(n):
        if is_midnight[i]:
            continue

        if in_position and i == exit_pos:
            ep = next_operable_pos(i)
            if ep is not None:
                exits.iloc[ep] = True
            in_position = False
            exit_pos = None

        if not in_position and raw_signal.iloc[i]:
            ep = next_operable_pos(i + 1)
            if ep is not None:
                entries.iloc[ep] = True
                in_position = True
                exit_pos = ep + hold

    if in_position and exit_pos is not None:
        ep = next_operable_pos(exit_pos)
        if ep is not None:
            exits.iloc[ep] = True
        elif exit_pos < n:
            # No quedan barras operables; cerrar en la ultima barra operable disponible
            for j in range(n - 1, -1, -1):
                if not is_midnight[j]:
                    exits.iloc[j] = True
                    break

    return entries, exits