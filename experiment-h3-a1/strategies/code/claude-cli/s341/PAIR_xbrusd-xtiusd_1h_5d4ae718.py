import pandas as pd
import numpy as np

PARAM_SPACE = {
    "anchor_len": (100, 1000, "int"),
    "vol_len": (10, 100, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (12, 240, "int"),
}


def indicators(df_a, df_b, anchor_len, vol_len, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    d = np.log(close_a) - np.log(close_b)

    anchor = d.rolling(anchor_len, min_periods=anchor_len).mean()
    std = d.rolling(vol_len, min_periods=vol_len).std()

    z = (d - anchor) / std

    # Percentil de la propia dispersion reciente (ultimas 500 barras),
    # usando solo informacion pasada hasta la barra actual.
    std_rank = std.rolling(500, min_periods=vol_len).rank(pct=True)

    out = pd.DataFrame(
        {
            "d": d,
            "anchor": anchor,
            "std": std,
            "z": z,
            "std_rank": std_rank,
        },
        index=d.index,
    )
    return out


def generate_signals(df_a, df_b, anchor_len, vol_len, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, anchor_len, vol_len, z_entry, z_exit, hold_max)
    z = ind["z"]
    std_rank = ind["std_rank"]

    valid = z.notna() & std_rank.notna()

    # Filtro: no entrar si la dispersion reciente esta en el percentil
    # superior de su propia distribucion (choque idiosincratico real,
    # el arbitrajista no cierra el hueco).
    vol_ok = std_rank <= 0.90

    z_stop = z_entry + 1.0  # desanclaje: el ancla quedo obsoleta

    n = len(z)
    index = z.index

    long_entry = pd.Series(False, index=index)
    long_exit = pd.Series(False, index=index)
    short_entry = pd.Series(False, index=index)
    short_exit = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    le = np.zeros(n, dtype=bool)
    lx = np.zeros(n, dtype=bool)
    se = np.zeros(n, dtype=bool)
    sx = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid_vals[i]:
            # sin dato valido: si estamos en posicion, seguimos contando
            if position != 0:
                bars_in_pos += 1
            continue

        zi = z_vals[i]

        if position == 0:
            if vol_ok_vals[i]:
                if zi < -z_entry:
                    le[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_entry:
                    se[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max or zi < -z_stop:
                lx[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_exit or bars_in_pos >= hold_max or zi > z_stop:
                sx[i] = True
                position = 0
                bars_in_pos = 0

    long_entry = pd.Series(le, index=index)
    long_exit = pd.Series(lx, index=index)
    short_entry = pd.Series(se, index=index)
    short_exit = pd.Series(sx, index=index)

    return long_entry, long_exit, short_entry, short_exit