import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (10, 80, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}

# Piso de volatilidad relativo fijo (no es libre: solo activa/desactiva el
# filtro de "residuo plano", no cambia su forma). Se exige que la desviación
# actual supere su propia mediana histórica.
_VOL_FLOOR = 1.0


def _spread_z(df_a, df_b, z_win):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=z_win, min_periods=z_win).mean()
    desv = s.rolling(window=z_win, min_periods=z_win).std(ddof=0)
    z = (s - media) / desv

    vol_ref_win = max(z_win * 4, z_win + 1)
    vol_mediana = desv.rolling(window=vol_ref_win, min_periods=vol_ref_win).median()
    vol_ok = desv > (_VOL_FLOOR * vol_mediana)

    return s, media, desv, z, vol_mediana, vol_ok


def indicators(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    s, media, desv, z, vol_mediana, vol_ok = _spread_z(df_a, df_b, z_win)
    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["vol_mediana"] = vol_mediana
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, z_stop, hold_max):
    s, media, desv, z, vol_mediana, vol_ok = _spread_z(df_a, df_b, z_win)
    idx = z.index
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    posicion = 0  # 0 sin posicion, 1 largo el spread, -1 corto el spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not pd.isna(zi)
        ok_i = bool(vol_ok_vals[i])

        if posicion == 0:
            if valido and ok_i:
                if zi < -z_entry:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif zi > z_entry:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            salir = False
            if valido and zi >= -z_exit:
                salir = True
            elif valido and zi < -z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            salir = False
            if valido and zi <= z_exit:
                salir = True
            elif valido and zi > z_stop:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto