import numpy as np
import pandas as pd
import math

# Ventana horaria (hora del índice, se asume UTC/hora servidor) que aproxima el
# solapamiento Londres-Nueva York, donde el arbitraje triangular eur/gbp tiene
# contrapartida real. No son parámetros libres del modelo: son una constante
# estructural del mercado (el solapamiento de sesiones), no un grado de libertad
# que cambie la forma de la señal.
SESSION_START_HOUR = 12
SESSION_END_HOUR = 16

PARAM_SPACE = {
    "med_win": (20, 150, "int"),     # ventana de la mediana-ancla del ratio sintético
    "atr_win": (5, 50, "int"),       # ventana de la variación media absoluta (escala robusta)
    "entry_k": (1.0, 3.5, "float"),  # umbral de disparo en unidades de escala robusta
    "exit_k": (0.0, 1.2, "float"),   # umbral de cierre por reversión
    "max_hold": (4, 48, "int"),      # barras máximas en posición (horas)
}


def _compute_core(df_a, df_b, med_win, atr_win):
    """Construye el ratio sintético eurusd/gbpusd (log-diferencia), su ancla
    de mediana móvil, su escala robusta (variación media absoluta) y la señal
    normalizada k, todo usando únicamente información hasta la barra actual."""
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    r = np.log(close_a) - np.log(close_b)

    # Ancla: mediana móvil (robusta a tramos tendenciales), no la media.
    median_r = r.rolling(window=med_win, min_periods=med_win).median()
    d = r - median_r

    # Escala: variación media absoluta de barra a barra sobre atr_win barras,
    # reescalada a la varianza acumulada de med_win barras. Robusta a saltos
    # puntuales (no se dispara igual que una desviación típica ante el propio
    # evento que se quiere capturar).
    abs_step = r.diff().abs()
    mad = abs_step.rolling(window=atr_win, min_periods=atr_win).mean()
    s = mad * math.sqrt(med_win)
    s_safe = s.replace(0.0, np.nan)

    k = d / s_safe

    hour = r.index.hour
    in_session = pd.Series(
        (hour >= SESSION_START_HOUR) & (hour < SESSION_END_HOUR),
        index=r.index,
    )

    return r, median_r, d, mad, s, k, in_session


def indicators(df_a, df_b, med_win, atr_win, entry_k, exit_k, max_hold):
    r, median_r, d, mad, s, k, in_session = _compute_core(df_a, df_b, med_win, atr_win)

    out = pd.DataFrame(
        {
            "ratio_log": r,
            "median_anchor": median_r,
            "displacement": d,
            "mad_scale": mad,
            "scale": s,
            "k": k,
            "in_session": in_session,
            "entry_k": entry_k,
            "exit_k": exit_k,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, med_win, atr_win, entry_k, exit_k, max_hold):
    r, median_r, d, mad, s, k, in_session = _compute_core(df_a, df_b, med_win, atr_win)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    k_vals = k.to_numpy()
    sess_vals = in_session.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (barato), -1 = corto spread (caro)
    bars_in_pos = 0

    for i in range(n):
        ki = k_vals[i]
        sess = bool(sess_vals[i])
        valid = not (ki != ki)  # not NaN

        if position == 0:
            if valid and sess:
                if ki <= -entry_k:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif ki >= entry_k:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            reverted = valid and (abs(ki) <= exit_k)
            timed_out = bars_in_pos >= max_hold
            session_over = not sess

            if reverted or timed_out or session_over:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short