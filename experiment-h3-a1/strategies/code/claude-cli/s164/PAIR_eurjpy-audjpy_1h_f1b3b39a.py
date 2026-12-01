import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread eurjpy-audjpy en 1h por z-score del residuo log
# ---------------------------------------------------------------------------
# s = log(close_A) - log(close_B)   (A = eurjpy, B = audjpy)
# z = (s - media_movil(s, ventana)) / std_movil(s, ventana)
#
# Entrada largo-spread (comprar A, vender B): z < -z_in, régimen de
# volatilidad normal (no decil superior de los últimos 500 valores de la
# volatilidad del spread) y el propio z ya gira hacia cero (|z| < |z_prev|).
# Entrada corto-spread: simétrico con z > +z_in.
#
# Salida: |z| cruza por debajo de z_out, o |z| supera z_stop (la
# dislocación se amplía y deja de ser un desfase transitorio), o se agotan
# hold_max barras en la posición.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),     # lookback para media/std del spread y de su volatilidad
    "z_in": (1.0, 3.0, "float"),      # umbral de entrada en desviaciones típicas
    "z_out": (0.1, 1.0, "float"),     # umbral de salida por reversión hacia cero
    "z_stop": (2.5, 6.0, "float"),    # umbral de salida por ruptura de la relación
    "hold_max": (5, 100, "int"),      # nº máximo de barras en la posición
}

_VOL_WINDOW = 500     # nº de observaciones sobre el que se mide el decil de volatilidad
_VOL_PCT = 0.90        # decil superior (percentil 90) de la volatilidad del spread


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    zscore = (spread - spread_mean) / spread_std

    # volatilidad del spread: std de las diferencias de s sobre 'ventana'
    diff_spread = spread.diff()
    spread_vol = diff_spread.rolling(ventana, min_periods=ventana).std()

    # umbral de régimen: decil superior de la volatilidad sobre las últimas
    # _VOL_WINDOW observaciones (ventana móvil, causal, sin centrar)
    min_p = min(_VOL_WINDOW, max(ventana * 2, 30))
    vol_threshold = spread_vol.rolling(_VOL_WINDOW, min_periods=min_p).quantile(_VOL_PCT)

    regime_ok = spread_vol < vol_threshold

    z_prev_abs = zscore.abs().shift(1)
    z_turning = zscore.abs() < z_prev_abs

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "spread_vol": spread_vol,
            "vol_threshold": vol_threshold,
            "regime_ok": regime_ok,
            "z_turning": z_turning,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max)

    idx = ind.index
    z = ind["zscore"]
    regime_ok = ind["regime_ok"]
    z_turning = ind["z_turning"]

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0   # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()
    turn_vals = z_turning.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        ri = regime_vals[i]
        ti = turn_vals[i]

        if pd.isna(zi) or pd.isna(ri) or pd.isna(ti):
            continue

        if position == 0:
            if (zi < -z_in) and ri and ti:
                entries_long.iat[i] = True
                position = 1
                bars_in_pos = 0
            elif (zi > z_in) and ri and ti:
                entries_short.iat[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            az = abs(zi)
            should_exit = (az < z_out) or (az > z_stop) or (bars_in_pos >= hold_max)

            if should_exit:
                if position == 1:
                    exits_long.iat[i] = True
                else:
                    exits_short.iat[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short