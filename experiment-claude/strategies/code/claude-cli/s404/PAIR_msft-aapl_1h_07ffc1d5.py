import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Estrategia: reversión del spread MSFT-AAPL tras dislocación de una sesión
# A = msft, B = aapl
# "Largo spread" = comprar A (msft) y vender B (aapl)
# "Corto spread" = vender A (msft) y comprar B (aapl)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana_corta": (2, 15, "int"),        # cubre sugeridos 3,5,8
    "ventana_larga": (40, 220, "int"),      # cubre sugeridos 60,100,160
    "umbral_z": (1.0, 3.5, "float"),        # cubre sugeridos 1.5,2.0,2.5
    "amplitud_min_bps": (40.0, 220.0, "float"),  # cubre sugeridos 60,100,150
    "hold_max": (5, 50, "int"),             # cubre sugeridos 10,20,35
}

# Parámetros internos fijos (no se exponen como libres para respetar el
# máximo de 5): fracción de cierre y multiplicador de stop sobre d de entrada.
_CIERRE_FRAC = 0.35
_STOP_MULT = 2.0


def indicators(df_a, df_b, ventana_corta, ventana_larga, umbral_z,
               amplitud_min_bps, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread en log-precio, solo con barras cerradas (sin shift negativo)
    r = np.log(close_a) - np.log(close_b)

    # Media y volatilidad de los cambios del spread sobre ventana larga
    mean_r = r.rolling(ventana_larga).mean()
    delta_r = r.diff()
    s = delta_r.rolling(ventana_larga).std()

    # Desvío respecto a la media (en log-retorno) y su versión normalizada
    d = r - mean_r
    z = d / (s * math.sqrt(ventana_corta))

    # Amplitud del desvío en puntos básicos
    d_bps = d * 10000.0

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["mean_r"] = mean_r
    out["s"] = s
    out["d"] = d
    out["z"] = z
    out["d_bps"] = d_bps
    return out


def generate_signals(df_a, df_b, ventana_corta, ventana_larga, umbral_z,
                      amplitud_min_bps, hold_max):
    ind = indicators(df_a, df_b, ventana_corta, ventana_larga, umbral_z,
                      amplitud_min_bps, hold_max)

    idx = ind.index
    n = len(idx)

    # Detección de primera barra de cada día (usando solo info ya conocida
    # en el índice de barras cerradas, no precios futuros)
    day_vals = pd.Series(idx).dt.date.values
    is_first_bar = np.empty(n, dtype=bool)
    is_first_bar[0] = True
    is_first_bar[1:] = day_vals[1:] != day_vals[:-1]

    z_vals = ind["z"].values
    d_bps_vals = ind["d_bps"].values

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_d_bps = 0.0
    entry_i = -1

    for i in range(n):
        z_i = z_vals[i]
        d_i = d_bps_vals[i]

        if np.isnan(z_i) or np.isnan(d_i):
            continue

        if position == 0:
            if is_first_bar[i]:
                # no abrir a caballo del gap nocturno
                continue
            if z_i < -umbral_z and abs(d_i) > amplitud_min_bps:
                entries_long[i] = True
                position = 1
                entry_d_bps = d_i
                entry_i = i
            elif z_i > umbral_z and abs(d_i) > amplitud_min_bps:
                entries_short[i] = True
                position = -1
                entry_d_bps = d_i
                entry_i = i
        else:
            bars_held = i - entry_i
            reacoplado = abs(d_i) < (_CIERRE_FRAC * amplitud_min_bps)
            ampliado = abs(d_i) > (_STOP_MULT * abs(entry_d_bps))
            agotado = bars_held >= hold_max

            if reacoplado or ampliado or agotado:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_i = -1
                entry_d_bps = 0.0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short