import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (20, 200, "int"),
    "pct_act": (0.60, 0.95, "float"),
    "div_umbral": (0.0005, 0.01, "float"),
    "revert_frac": (0.2, 0.8, "float"),
    "hold_max": (3, 60, "int"),
}


def indicators(df_a, df_b, act_n, pct_act, div_umbral, revert_frac, hold_max):
    # df_a = ndx, df_b = sp500
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    vol_ratio = df_a["volume"] / df_b["volume"]
    # percentil causal del ratio de actividad dentro de una ventana móvil:
    # rolling().rank(pct=True) solo usa datos hasta la barra actual.
    activity_pct = vol_ratio.rolling(act_n, min_periods=act_n).rank(pct=True)

    div = ret_a - ret_b

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "vol_ratio": vol_ratio,
            "activity_pct": activity_pct,
            "div": div,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, act_n, pct_act, div_umbral, revert_frac, hold_max):
    ind = indicators(df_a, df_b, act_n, pct_act, div_umbral, revert_frac, hold_max)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    activity_pct = ind["activity_pct"].to_numpy()
    div = ind["div"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    base_div = 0.0
    cum_since_entry = 0.0
    bars_held = 0

    for i in range(n):
        d = div[i]
        act = activity_pct[i]

        if position != 0:
            bars_held += 1
            if not np.isnan(d):
                cum_since_entry += d

            exit_now = False
            if position == 1:
                # se entró con divergencia negativa (base_div < 0);
                # reversión = acumular divergencia positiva de vuelta
                if cum_since_entry >= -revert_frac * base_div:
                    exit_now = True
            else:
                # se entró con divergencia positiva (base_div > 0);
                # reversión = acumular divergencia negativa de vuelta
                if cum_since_entry <= -revert_frac * base_div:
                    exit_now = True

            if bars_held >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                base_div = 0.0
                cum_since_entry = 0.0
                bars_held = 0
            continue

        if np.isnan(act) or np.isnan(d):
            continue

        if act > pct_act and d > div_umbral:
            # spread caro: vender ndx / comprar sp500 -> corto el spread
            position = -1
            base_div = d
            cum_since_entry = 0.0
            bars_held = 0
            entradas_corto.iloc[i] = True
        elif act > pct_act and d < -div_umbral:
            # spread barato: comprar ndx / vender sp500 -> largo el spread
            position = 1
            base_div = d
            cum_since_entry = 0.0
            bars_held = 0
            entradas_largo.iloc[i] = True

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto