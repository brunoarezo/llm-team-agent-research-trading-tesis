import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_disp": (3, 24, "int"),
    "n_vol": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_z_stop": (3.0, 6.0, "float"),
    "hold_bars": (12, 60, "int"),
}


def _log_spread(df_a, df_b):
    close_a = df_a["close"].reindex(df_b.index).ffill()
    close_b = df_b["close"]
    s = np.log(close_a) - np.log(close_b)
    return s


def indicators(df_a, df_b, n_disp, n_vol, umbral_z, umbral_z_stop, hold_bars):
    s = _log_spread(df_a, df_b)

    incrementos = s.diff()
    sigma_barra = incrementos.rolling(window=n_vol, min_periods=n_vol).std()
    sigma_disp = sigma_barra * np.sqrt(n_disp)

    d = s - s.shift(n_disp)
    z = d / sigma_disp.replace(0.0, np.nan)

    hora = s.index.hour
    en_sesion = ((hora >= 0) & (hora < 20))

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["desplazamiento"] = d
    out["sigma_barra"] = sigma_barra
    out["sigma_disp"] = sigma_disp
    out["z"] = z
    out["en_sesion"] = en_sesion
    return out


def generate_signals(df_a, df_b, n_disp, n_vol, umbral_z, umbral_z_stop, hold_bars):
    ind = indicators(df_a, df_b, n_disp, n_vol, umbral_z, umbral_z_stop, hold_bars)
    z = ind["z"]
    en_sesion = ind["en_sesion"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()

    umbral_sal = umbral_z * 0.5

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and sesion_vals[i]:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido:
                if posicion == 1:
                    if zi >= -umbral_sal:
                        salir = True
                    elif zi < -umbral_z_stop:
                        salir = True
                elif posicion == -1:
                    if zi <= umbral_sal:
                        salir = True
                    elif zi > umbral_z_stop:
                        salir = True
            if barras_en_pos >= hold_bars:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto