import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (4, 36, "int"),          # barras de desplazamiento del spread (lookback)
    "n_vol": (50, 400, "int"),    # ventana para la desviación típica del desplazamiento
    "umbral_z": (1.0, 4.0, "float"),   # umbral de entrada sobre el z-score del desplazamiento
    "f_revert": (0.2, 0.8, "float"),   # fracción del desplazamiento que debe revertir para salir
    "m_stop": (1.0, 4.0, "float"),     # múltiplo del desplazamiento inicial para el corte de pérdidas
}


def indicators(df_a, df_b, k, n_vol, umbral_z, f_revert, m_stop):
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(idx)

    s = np.log(close_a) - np.log(close_b)          # spread log(AUDUSD) - log(NZDUSD)
    d = s - s.shift(k)                              # desplazamiento del spread en k barras
    d_std = d.rolling(window=n_vol, min_periods=n_vol).std()
    z = d / d_std                                    # desplazamiento normalizado

    hour = pd.Series(idx.hour, index=idx)
    in_window = (hour >= 21) | (hour <= 6)            # sesión Sídney/Tokio, Londres cerrado

    out = pd.DataFrame(
        {
            "s": s,
            "d": d,
            "d_std": d_std,
            "z": z,
            "hour": hour,
            "in_window": in_window,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, k, n_vol, umbral_z, f_revert, m_stop):
    ind = indicators(df_a, df_b, k, n_vol, umbral_z, f_revert, m_stop)
    idx = ind.index
    n = len(idx)

    s_vals = ind["s"].values
    z_vals = ind["z"].values
    d_vals = ind["d"].values
    in_window_vals = ind["in_window"].values
    hour_vals = ind["hour"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0            # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_s = math.nan
    entry_disp = math.nan   # magnitud del desplazamiento que originó la entrada
    entry_idx = -1

    for i in range(n):
        zi = z_vals[i]
        si = s_vals[i]
        valid_z = not math.isnan(zi)
        valid_s = not math.isnan(si)

        if position != 0:
            exit_now = False
            if valid_s and not math.isnan(entry_s) and not math.isnan(entry_disp) and entry_disp > 0:
                move = si - entry_s
                if position == 1:
                    reverted = move >= f_revert * entry_disp
                    stopped = (-move) >= m_stop * entry_disp
                else:
                    reverted = (-move) >= f_revert * entry_disp
                    stopped = move >= m_stop * entry_disp
                exit_now = reverted or stopped

            time_exit = (hour_vals[i] == 12) and (i > entry_idx)

            if exit_now or time_exit:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                entry_s = math.nan
                entry_disp = math.nan
                entry_idx = -1
                continue  # no reabrir posición en la misma barra de salida

        if position == 0 and in_window_vals[i] and valid_z:
            di = d_vals[i]
            if not math.isnan(di):
                if zi < -umbral_z:
                    entradas_largo[i] = True
                    position = 1
                    entry_s = si
                    entry_disp = abs(di)
                    entry_idx = i
                elif zi > umbral_z:
                    entradas_corto[i] = True
                    position = -1
                    entry_s = si
                    entry_disp = abs(di)
                    entry_idx = i

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto