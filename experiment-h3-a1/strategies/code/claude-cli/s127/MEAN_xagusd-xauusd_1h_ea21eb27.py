import pandas as pd
import numpy as np
import math

# Contrato de pares:
#   df_a -> xagusd (plata)
#   df_b -> xauusd (oro, usado solo como filtro de confirmacion)

PARAM_SPACE = {
    "ret_n": (2, 24, "int"),        # ventana de retorno para r_ag / r_au y base de la media del ratio (ret_n*3)
    "k": (0.5, 3.5, "float"),       # multiplo de la desviacion movil de r_ag para considerar "movimiento grande"
    "conf_frac": (0.0, 0.8, "float"),  # fraccion maxima que puede moverse el oro para confirmar idiosincrasia de la plata
    "vol_n": (100, 400, "int"),     # ventana de la desviacion movil de r_ag (referencia: 250)
    "hold_max": (10, 80, "int"),    # barras maximas en la posicion antes de forzar salida
}


def indicators(df_a, df_b, ret_n, k, conf_frac, vol_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r_ag = close_a.pct_change(ret_n)
    r_au = close_b.pct_change(ret_n)

    vol_ag = r_ag.rolling(vol_n).std()

    upper_thresh = k * vol_ag
    lower_thresh = -k * vol_ag

    ratio = close_a / close_b
    ratio_ma = ratio.rolling(ret_n * 3).mean()

    cheap_cond = (r_ag < lower_thresh) & (r_au > conf_frac * r_ag)
    expensive_cond = (r_ag > upper_thresh) & (r_au < conf_frac * r_ag)

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["vol_ag"] = vol_ag
    out["upper_thresh"] = upper_thresh
    out["lower_thresh"] = lower_thresh
    out["ratio"] = ratio
    out["ratio_ma"] = ratio_ma
    out["cheap_cond"] = cheap_cond
    out["expensive_cond"] = expensive_cond
    return out


def generate_signals(df_a, df_b, ret_n, k, conf_frac, vol_n, hold_max):
    ind = indicators(df_a, df_b, ret_n, k, conf_frac, vol_n, hold_max)

    cheap = ind["cheap_cond"].fillna(False)
    expensive = ind["expensive_cond"].fillna(False)
    ratio = ind["ratio"]
    ratio_ma = ind["ratio_ma"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (plata cara/barata segun corresponda), -1 = corto spread
    bars_held = 0

    r_vals = ratio.values
    rma_vals = ratio_ma.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    for i in range(n):
        exited_this_bar = False

        if position != 0:
            bars_held += 1
            r_i = r_vals[i]
            rma_i = rma_vals[i]
            reverted = False
            if not (math.isnan(r_i) or math.isnan(rma_i)):
                if position == 1 and r_i >= rma_i:
                    reverted = True
                elif position == -1 and r_i <= rma_i:
                    reverted = True

            if reverted or bars_held >= hold_max:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_held = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            c = cheap_vals[i]
            e = expensive_vals[i]
            if c and not e:
                entries_long.iloc[i] = True
                position = 1
                bars_held = 0
            elif e and not c:
                entries_short.iloc[i] = True
                position = -1
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short