import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 80, "int"),
    "z_in": (1.0, 4.0, "float"),
    "rev_frac": (0.2, 0.9, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df_a, df_b, vol_n, z_in, rev_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r1 = np.log(close_a / close_a.shift(1))
    r2 = np.log(close_b / close_b.shift(1))

    d = r1 - r2
    d_std = d.rolling(window=vol_n, min_periods=vol_n).std()

    z = d / d_std

    out = pd.DataFrame(index=df_a.index)
    out["r1"] = r1
    out["r2"] = r2
    out["d"] = d
    out["d_std"] = d_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, vol_n, z_in, rev_frac, hold_max):
    ind = indicators(df_a, df_b, vol_n, z_in, rev_frac, hold_max)
    d = ind["d"]
    z = ind["z"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    d_vals = d.values
    z_vals = z.values

    valid = ~np.isnan(z_vals)

    # Estado del motor de posición del spread:
    # 0 = plano, 1 = largo spread, -1 = corto spread
    state = 0
    entry_move = 0.0   # magnitud del desplazamiento de d en la entrada (positivo)
    cum_since_entry = 0.0  # suma acumulada de d desde la entrada
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        di = d_vals[i]
        zi = z_vals[i]

        if state == 0:
            # Evaluar entrada: dislocación de un solo día
            if zi < -z_in:
                # spread barato -> largo spread (comprar A, vender B)
                entradas_largo.iloc[i] = True
                state = 1
                entry_move = abs(di)
                cum_since_entry = di
                bars_in_pos = 1
            elif zi > z_in:
                # spread caro -> corto spread (vender A, comprar B)
                entradas_corto.iloc[i] = True
                state = -1
                entry_move = abs(di)
                cum_since_entry = di
                bars_in_pos = 1
        else:
            # Ya en posición: actualizar acumulado y evaluar salida
            cum_since_entry += di
            bars_in_pos += 1

            reverted = False
            if entry_move > 0:
                if state == 1:
                    # entramos porque d era muy negativo; reversión = subida acumulada
                    reverted = cum_since_entry >= rev_frac * entry_move
                else:
                    # entramos porque d era muy positivo; reversión = caida acumulada
                    reverted = cum_since_entry <= -rev_frac * entry_move

            timed_out = bars_in_pos >= hold_max

            if reverted or timed_out:
                if state == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                state = 0
                entry_move = 0.0
                cum_since_entry = 0.0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto