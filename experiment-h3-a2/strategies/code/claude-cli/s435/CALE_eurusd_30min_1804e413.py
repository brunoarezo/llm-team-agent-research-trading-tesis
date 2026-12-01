import pandas as pd
import numpy as np
import math

# --- Constantes de mecanismo (no son grados de libertad de optimización) ---
# fix_hour: ancla del fixing WM/Reuters de Londres (16:00). Se fija al centro
# de la banda sugerida [14,18] para no exceder el máximo de 5 parámetros
# libres del contrato, manteniendo el anclaje económico de la tesis.
_FIX_HOUR = 16
# sd_len: ventana de volatilidad de referencia, fijada al centro de la banda
# sugerida [200,2000] por la misma razón.
_SD_LEN = 500

PARAM_SPACE = {
    "pre_bars": (1, 6, "int"),
    "drop_mult": (0.3, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "recover_frac": (0.2, 1.0, "float"),
    "stop_sigma": (1.0, 4.0, "float"),
}


def indicators(df, pre_bars, drop_mult, hold_bars, recover_frac, stop_sigma):
    logc = np.log(df["close"])
    ret1 = logc.diff()

    # sigma usa solo retornos ya cerrados y estrictamente anteriores a la
    # barra actual (shift(1) antes del rolling) -> sin información futura.
    sigma = ret1.shift(1).rolling(_SD_LEN).std()

    # r = desplazamiento en la ventana de pre-cobertura: log(close_fix) -
    # log(close de la barra anterior al inicio de la ventana de pre_bars barras).
    r = logc - logc.shift(pre_bars)
    r_norm = r / sigma

    is_fix = ((df.index.hour == _FIX_HOUR) & (df.index.minute == 0)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["r_norm"] = r_norm
    out["is_fix"] = is_fix
    return out


def generate_signals(df, pre_bars, drop_mult, hold_bars, recover_frac, stop_sigma):
    ind = indicators(df, pre_bars, drop_mult, hold_bars, recover_frac, stop_sigma)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    r_norm = ind["r_norm"].to_numpy()
    r_val = ind["r"].to_numpy()
    sigma_val = ind["sigma"].to_numpy()
    is_fix = ind["is_fix"].to_numpy().astype(bool)

    in_pos = False
    entry_price = 0.0
    entry_r = 0.0
    entry_sigma = 0.0
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            c = close[i]
            exit_now = False

            # (a) salida por tiempo: ventana de reversión acotada.
            if bars_held >= hold_bars:
                exit_now = True

            # (b) la concesión se ha devuelto: fracción recover_frac del
            # desplazamiento original ya recuperada.
            if (not exit_now) and (not np.isnan(entry_r)) and entry_r < 0:
                recovered = np.log(c) - np.log(entry_price)
                frac = recovered / (-entry_r)
                if frac >= recover_frac:
                    exit_now = True

            # (c) stop: el desplazamiento no era pre-cobertura sino
            # información que sigue llegando.
            if (not exit_now) and (not np.isnan(entry_sigma)):
                stop_level = entry_price * math.exp(-stop_sigma * entry_sigma)
                if c < stop_level:
                    exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_pos = False
            continue

        if is_fix[i]:
            rn = r_norm[i]
            if not np.isnan(rn) and rn <= -drop_mult:
                entries.iat[i] = True
                in_pos = True
                entry_price = close[i]
                entry_r = r_val[i]
                entry_sigma = sigma_val[i]
                bars_held = 0

    return entries, exits