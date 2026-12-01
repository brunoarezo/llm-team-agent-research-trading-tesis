import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Momentum de medio plazo con filtro de suavidad de trayectoria (NDX, 2h)
#
# Tesis ("frog in the pan"): el momentum reciente predice mejor la
# continuación cuando llega en pasos pequeños y frecuentes (información
# gradual, infrautilizada por atención limitada) que cuando llega en saltos
# grandes y discretos (información que se descuenta de inmediato). Se compra
# el tramo alcista "suave" y se rechaza explícitamente el que viene dominado
# por una o pocas barras grandes.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "mom_n": (5, 40, "int"),        # barras de la ventana de momentum reciente
    "mom_q": (0.5, 0.95, "float"),  # cuantil histórico mínimo que debe superar ese momentum
    "frac_up": (0.5, 0.9, "float"), # fracción mínima de barras alcistas dentro de la ventana
    "max_jump": (0.15, 0.6, "float"),  # máxima contribución de una sola barra al retorno total
    "hold_bars": (5, 40, "int"),    # barras máximas en cartera tras la entrada
}


def _compute_raw(df, mom_n, mom_q, frac_up, max_jump):
    """Construye las series continuas subyacentes, todas causales."""
    close = df["close"]

    # Retorno acumulado de las últimas mom_n barras (momentum reciente).
    mom_ret = close / close.shift(mom_n) - 1.0

    # Distribución histórica de ese mismo momentum, mirando solo el pasado:
    # se usa shift(1) antes del rolling para que la ventana de referencia no
    # incluya la barra actual (comparamos el valor de hoy contra la historia
    # previa, no contra sí mismo).
    hist_n = int(max(mom_n * 10, 100))
    mom_threshold = (
        mom_ret.shift(1).rolling(hist_n, min_periods=hist_n).quantile(mom_q)
    )

    # Retorno barra a barra, para medir "suavidad" del tramo.
    bar_ret = close.pct_change()

    # Fracción de barras con cierre al alza dentro de la ventana de momentum.
    up_flag = (bar_ret > 0).astype(float)
    frac_up_actual = up_flag.rolling(mom_n, min_periods=mom_n).mean()

    # Peso del mayor movimiento de una sola barra dentro del retorno total
    # acumulado del tramo (si es alto, el momentum vino de un salto, no de
    # una subida gradual).
    max_single_abs = bar_ret.abs().rolling(mom_n, min_periods=mom_n).max()
    mom_ret_abs = mom_ret.abs().replace(0.0, np.nan)
    max_jump_actual = max_single_abs / mom_ret_abs

    return mom_ret, mom_threshold, frac_up_actual, max_jump_actual


def indicators(df, mom_n, mom_q, frac_up, max_jump, hold_bars):
    mom_ret, mom_threshold, frac_up_actual, max_jump_actual = _compute_raw(
        df, mom_n, mom_q, frac_up, max_jump
    )

    raw_signal = (
        (mom_ret > 0)
        & (mom_ret > mom_threshold)
        & (frac_up_actual > frac_up)
        & (max_jump_actual < max_jump)
    ).astype(float)

    out = pd.DataFrame(index=df.index)
    out["mom_ret"] = mom_ret
    out["mom_threshold"] = mom_threshold
    out["frac_up_actual"] = frac_up_actual
    out["max_jump_actual"] = max_jump_actual
    out["raw_signal"] = raw_signal
    return out


def generate_signals(df, mom_n, mom_q, frac_up, max_jump, hold_bars):
    mom_ret, mom_threshold, frac_up_actual, max_jump_actual = _compute_raw(
        df, mom_n, mom_q, frac_up, max_jump
    )

    raw_signal = (
        (mom_ret > 0)
        & (mom_ret > mom_threshold)
        & (frac_up_actual > frac_up)
        & (max_jump_actual < max_jump)
    ).fillna(False).to_numpy()

    mom_ret_vals = mom_ret.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_signal[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            m = mom_ret_vals[i]
            momentum_broke = np.isnan(m) or (m <= 0)
            if bars_in_trade >= hold_bars or momentum_broke:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits