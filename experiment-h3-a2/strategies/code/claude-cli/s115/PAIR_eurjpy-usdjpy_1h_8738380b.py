import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima de reversion del residuo euro-yen contra dolar-yen
# Par: eurjpy (A) / usdjpy (B)
# Residuo r = log(eurjpy) - log(usdjpy)  ~=  log(eurusd) implicito
# Se opera el z-score del residuo contra su propia media/desviacion movil,
# filtrado por un regimen de volatilidad "normal o bajo" (si el residuo se
# expande en volatilidad respecto a su nivel de fondo, la dislocacion deja
# de ser flujo tecnico y pasa a ser informacion: se desactiva la entrada).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "z_n": (10, 100, "int"),           # ventana de media/desviacion del residuo
    "umbral_entrada": (1.0, 3.0, "float"),  # umbral de entrada en z-score
    "umbral_stop": (3.0, 6.0, "float"),     # umbral de stop por divergencia
    "hold_max": (10, 150, "int"),      # barras maximas en posicion
    "vol_mult": (1.0, 2.5, "float"),   # tolerancia del filtro de regimen de vol
}

_VOL_N_MULT = 5     # ventana larga de volatilidad = z_n * _VOL_N_MULT (no es libre)
_EXIT_FRAC = 0.4    # umbral de salida = umbral_entrada * _EXIT_FRAC (no es libre)


def indicators(df_a, df_b, z_n, umbral_entrada, umbral_stop, hold_max, vol_mult):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    r = log_a - log_b  # residuo: log(eurjpy) - log(usdjpy)

    media = r.rolling(z_n, min_periods=z_n).mean()
    sigma = r.rolling(z_n, min_periods=z_n).std(ddof=0)
    sigma_safe = sigma.replace(0.0, np.nan)
    z = (r - media) / sigma_safe

    vol_n = z_n * _VOL_N_MULT
    vol_corta = r.rolling(z_n, min_periods=z_n).std(ddof=0)
    vol_larga = r.rolling(vol_n, min_periods=vol_n).std(ddof=0)
    regime_ok = vol_corta <= (vol_mult * vol_larga)

    z_exit_level = umbral_entrada * _EXIT_FRAC

    out = pd.DataFrame(
        {
            "r": r,
            "media": media,
            "sigma": sigma,
            "z": z,
            "vol_corta": vol_corta,
            "vol_larga": vol_larga,
            "regime_ok": regime_ok.astype(bool),
            "z_exit_level": z_exit_level,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, umbral_entrada, umbral_stop, hold_max, vol_mult):
    ind = indicators(df_a, df_b, z_n, umbral_entrada, umbral_stop, hold_max, vol_mult)
    idx = ind.index

    z_vals = ind["z"].to_numpy()
    regime_vals = ind["regime_ok"].to_numpy()
    z_exit_level = float(umbral_entrada) * _EXIT_FRAC

    entradas_largo = np.zeros(len(idx), dtype=bool)
    salidas_largo = np.zeros(len(idx), dtype=bool)
    entradas_corto = np.zeros(len(idx), dtype=bool)
    salidas_corto = np.zeros(len(idx), dtype=bool)

    state = 0        # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        reg = regime_vals[i]

        if np.isnan(zi):
            if state != 0:
                bars_in_pos += 1
            continue

        if state == 0:
            if reg and zi <= -umbral_entrada:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif reg and zi >= umbral_entrada:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if abs(zi) <= z_exit_level or abs(zi) >= umbral_stop or bars_in_pos >= hold_max:
                salidas_largo[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if abs(zi) <= z_exit_level or abs(zi) >= umbral_stop or bars_in_pos >= hold_max:
                salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto