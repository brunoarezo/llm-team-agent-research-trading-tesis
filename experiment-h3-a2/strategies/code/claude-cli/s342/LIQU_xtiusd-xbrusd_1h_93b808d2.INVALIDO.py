import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_act": (10, 60, "int"),
    "mult_rango": (1.1, 3.0, "float"),
    "mult_salida": (0.8, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "sl_rango": (1.0, 5.0, "float"),
}


def indicators(df_a, df_b, n_act, mult_rango, mult_salida, hold_max, sl_rango):
    # df_a = xtiusd (WTI), df_b = xbrusd (Brent)
    eps = 1e-12

    r_a = (df_a["high"] - df_a["low"]) / df_a["close"].replace(0, np.nan)
    r_b = (df_b["high"] - df_b["low"]) / df_b["close"].replace(0, np.nan)

    vol_ma_a = df_a["volume"].rolling(n_act, min_periods=n_act).mean()
    vol_ma_b = df_b["volume"].rolling(n_act, min_periods=n_act).mean()

    a_act = df_a["volume"] / vol_ma_a.replace(0, np.nan)
    b_act = df_b["volume"] / vol_ma_b.replace(0, np.nan)

    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    ratio_r = r_a / r_b.replace(0, np.nan).abs().clip(lower=eps)
    ratio_a = a_act / b_act.replace(0, np.nan).abs().clip(lower=eps)

    rango_medio_wti = r_a.rolling(n_act, min_periods=n_act).mean()

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["a_act"] = a_act
    out["b_act"] = b_act
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["ratio_r"] = ratio_r
    out["ratio_a"] = ratio_a
    out["rango_medio_wti"] = rango_medio_wti
    return out


def generate_signals(df_a, df_b, n_act, mult_rango, mult_salida, hold_max, sl_rango):
    ind = indicators(df_a, df_b, n_act, mult_rango, mult_salida, hold_max, sl_rango)

    ratio_r = ind["ratio_r"]
    ratio_a = ind["ratio_a"]
    ret_a = ind["ret_a"]
    ret_b = ind["ret_b"]
    rango_medio_wti = ind["rango_medio_wti"]

    valid = ratio_r.notna() & ratio_a.notna() & ret_a.notna() & ret_b.notna() & rango_medio_wti.notna()

    cheap = valid & (ratio_r >= mult_rango) & (ratio_a >= mult_rango) & (ret_a < 0) & (ret_a < ret_b)
    expensive = valid & (ratio_r >= mult_rango) & (ratio_a >= mult_rango) & (ret_a > 0) & (ret_a > ret_b)

    normaliza = valid & (ratio_r < mult_salida)

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    close_a = df_a["close"].values
    close_b = df_b["close"].values
    cheap_v = cheap.values
    expensive_v = expensive.values
    normaliza_v = normaliza.values
    rango_v = rango_medio_wti.values

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    bars_held = 0
    entry_a = np.nan
    entry_b = np.nan

    for i in range(n):
        if pos == 0:
            if cheap_v[i]:
                pos = 1
                bars_held = 0
                entry_a = close_a[i]
                entry_b = close_b[i]
                entradas_largo.iloc[i] = True
            elif expensive_v[i]:
                pos = -1
                bars_held = 0
                entry_a = close_a[i]
                entry_b = close_b[i]
                entradas_corto.iloc[i] = True
        else:
            bars_held += 1
            salir = False

            if normaliza_v[i]:
                salir = True

            if not salir and bars_held >= hold_max:
                salir = True

            if not salir and not np.isnan(rango_v[i]) and entry_a > 0 and entry_b > 0:
                spread_pnl = pos * ((close_a[i] / entry_a) - (close_b[i] / entry_b))
                if spread_pnl < -sl_rango * rango_v[i]:
                    salir = True

            if salir:
                if pos == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                pos = 0
                bars_held = 0
                entry_a = np.nan
                entry_b = np.nan

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto