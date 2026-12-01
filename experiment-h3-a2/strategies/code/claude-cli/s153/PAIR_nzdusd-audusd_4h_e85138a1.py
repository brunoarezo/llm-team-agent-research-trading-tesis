import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversion del spread NZDUSD-AUDUSD por z-score del log-cociente en 4h
# ---------------------------------------------------------------------------
# A = nzdusd, B = audusd
# spread = log(nzdusd) - log(audusd)
# z-score = (spread - media_movil(ventana)) / desviacion_movil(ventana)
#
# Largo del spread  -> comprar nzdusd, vender audusd (se entra cuando el
#                       spread queda "barato": z cruza hacia abajo -entry_z)
# Corto del spread   -> vender nzdusd, comprar audusd (se entra cuando el
#                       spread queda "caro": z cruza hacia arriba +entry_z)
#
# Salida: el z-score cruza de vuelta hacia la media el nivel exit_z, o se
# alcanzan hold_max barras desde la entrada, lo que ocurra primero.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (40, 260, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    # evita division por cero / desviaciones degeneradas sin usar datos futuros
    desv_segura = desv.where(desv > 1e-12, np.nan)
    zscore = (spread - media) / desv_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desv,
            "zscore": zscore,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["zscore"]

    idx = z.index
    n = len(idx)
    z_vals = z.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            prev_z = zi
            continue

        if position == 0:
            if not np.isnan(prev_z):
                # spread "barato": cruce hacia abajo de -entry_z
                if zi < -entry_z and prev_z >= -entry_z:
                    entradas_largo[i] = True
                    position = 1
                    bars_in_pos = 0
                # spread "caro": cruce hacia arriba de +entry_z
                elif zi > entry_z and prev_z <= entry_z:
                    entradas_corto[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                if zi >= -exit_z or bars_in_pos >= hold_max:
                    salidas_largo[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= exit_z or bars_in_pos >= hold_max:
                    salidas_corto[i] = True
                    position = 0
                    bars_in_pos = 0

        prev_z = zi

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto