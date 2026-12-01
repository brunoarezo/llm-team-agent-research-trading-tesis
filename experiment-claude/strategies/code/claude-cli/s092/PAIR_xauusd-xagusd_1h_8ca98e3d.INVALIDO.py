import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Convención de instrumentos (par oro-plata):
#   df_a = XAUUSD (oro)   -> variable explicativa
#   df_b = XAGUSD (plata) -> variable explicada
#
# Se regresa log(plata) sobre log(oro) con ventana móvil larga (beta_win),
# usando los coeficientes de la barra anterior (rezago de 1) para que el
# residuo de la barra actual no incorpore información de la propia barra.
#
# Contrato de señales: "Largo" = comprar A (oro) y vender B (plata).
# Cuando el residuo está CARO (z > +z_in, la plata está sobrevalorada frente
# al oro) se espera reversión a la baja del residuo -> se abre LARGO el
# spread (compra oro / vende plata).
# Cuando el residuo está BARATO (z < -z_in, la plata está infravalorada
# frente al oro) se espera reversión al alza -> se abre CORTO el spread
# (vende oro / compra plata), que es exactamente "largo plata / corto oro"
# que describe la idea para el caso barato.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "beta_win": (100, 900, "int"),     # ventana larga de la regresión móvil (absorbe la deriva de meses)
    "media_z": (25, 200, "int"),       # ventana de media/desv "habitual" del residuo para el z-score
    "disp_win": (3, 20, "int"),        # ventana corta de dispersión "reciente" del residuo
    "disp_mult": (0.8, 2.5, "float"),  # cuánto debe dispararse la dispersión reciente vs la habitual
    "z_in": (1.0, 3.0, "float"),       # umbral de entrada en z-score
}

HOLD_MAX = 200  # barras máximas en posición (constante fija, no es parámetro libre)
WEAK_EXIT_Z = 0.75  # |z| por debajo del cual se cierra si el filtro de dispersión ya no está activo


def indicators(df_a, df_b, beta_win, media_z, disp_win, disp_mult, z_in):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Regresión móvil de log_b sobre log_a: beta = cov(a,b)/var(a), alpha = mean(b) - beta*mean(a)
    roll_cov = log_a.rolling(beta_win).cov(log_b)
    roll_var = log_a.rolling(beta_win).var()
    mean_a = log_a.rolling(beta_win).mean()
    mean_b = log_b.rolling(beta_win).mean()

    beta_raw = roll_cov / roll_var.replace(0, np.nan)
    alpha_raw = mean_b - beta_raw * mean_a

    # Coeficientes rezagados una barra: para explicar la barra t se usan los
    # coeficientes estimados con datos hasta t-1 (evita mirar la propia barra).
    beta = beta_raw.shift(1)
    alpha = alpha_raw.shift(1)

    resid = log_b - (alpha + beta * log_a)

    mean_r = resid.rolling(media_z).mean()
    std_r = resid.rolling(media_z).std().replace(0, np.nan)
    z = (resid - mean_r) / std_r

    std_disp = resid.rolling(disp_win).std()
    disp_ratio = std_disp / std_r

    filtro = std_disp > (disp_mult * std_r)
    filtro = filtro.fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["alpha"] = alpha
    out["resid"] = resid
    out["mean_r"] = mean_r
    out["std_r"] = std_r
    out["std_disp"] = std_disp
    out["disp_ratio"] = disp_ratio
    out["z"] = z
    out["filtro"] = filtro
    return out


def generate_signals(df_a, df_b, beta_win, media_z, disp_win, disp_mult, z_in):
    ind = indicators(df_a, df_b, beta_win, media_z, disp_win, disp_mult, z_in)
    z = ind["z"]
    filtro = ind["filtro"]
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo A/corto B), -1 = corto spread
    bars_in_trade = 0
    prev_z = np.nan

    z_vals = z.to_numpy()
    filtro_vals = filtro.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        fi = bool(filtro_vals[i])

        if math.isnan(zi):
            prev_z = zi
            continue

        if position == 0:
            if fi and zi > z_in:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif fi and zi < -z_in:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            cross_zero = (not math.isnan(prev_z)) and prev_z > 0 and zi <= 0
            weak_exit = (not fi) and abs(zi) < WEAK_EXIT_Z
            timeout = bars_in_trade >= HOLD_MAX
            if cross_zero or weak_exit or timeout:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            cross_zero = (not math.isnan(prev_z)) and prev_z < 0 and zi >= 0
            weak_exit = (not fi) and abs(zi) < WEAK_EXIT_Z
            timeout = bars_in_trade >= HOLD_MAX
            if cross_zero or weak_exit or timeout:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_trade = 0

        prev_z = zi

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto