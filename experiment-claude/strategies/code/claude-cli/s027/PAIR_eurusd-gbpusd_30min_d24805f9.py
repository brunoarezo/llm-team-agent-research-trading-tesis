import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_disloc": (1.0, 4.0, "float"),
    "r_quieto": (0.1, 1.0, "float"),
    "fade_frac": (0.2, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df_a, df_b, n_vol, k_disloc, r_quieto, fade_frac, hold_bars):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ret_a = log_a.diff()
    ret_b = log_b.diff()

    # Volatilidad causal: desviación típica de los n_vol retornos previos,
    # excluyendo el retorno de la barra actual (shift(1) antes del rolling).
    vol_a = ret_a.shift(1).rolling(n_vol, min_periods=n_vol).std()
    vol_b = ret_b.shift(1).rolling(n_vol, min_periods=n_vol).std()

    spread = log_a - log_b

    score_a = ret_a / vol_a
    score_b = ret_b / vol_b

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["spread"] = spread
    out["score_a"] = score_a
    out["score_b"] = score_b
    return out


def generate_signals(df_a, df_b, n_vol, k_disloc, r_quieto, fade_frac, hold_bars):
    ind = indicators(df_a, df_b, n_vol, k_disloc, r_quieto, fade_frac, hold_bars)
    idx = ind.index
    n = len(idx)

    ret_a = ind["ret_a"].to_numpy()
    ret_b = ind["ret_b"].to_numpy()
    score_a = ind["score_a"].to_numpy()
    score_b = ind["score_b"].to_numpy()
    spread = ind["spread"].to_numpy()

    # Se construyen listas planas de Python (no arrays derivados de vistas
    # de solo lectura) y se envuelven en Series al final.
    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_spread = 0.0
    dislocation_mag = 0.0
    bars_held = 0

    for i in range(n):
        sa = score_a[i]
        sb = score_b[i]

        if np.isnan(sa) or np.isnan(sb) or np.isnan(spread[i]):
            continue

        if position == 0:
            # Spread barato: eurusd cae aislado, o gbpusd sube aislado.
            a_down_alone = (sa < -k_disloc) and (abs(sb) < r_quieto)
            b_up_alone = (sb > k_disloc) and (abs(sa) < r_quieto)
            cheap = a_down_alone or b_up_alone

            # Spread caro: gbpusd cae aislado, o eurusd sube aislado.
            b_down_alone = (sb < -k_disloc) and (abs(sa) < r_quieto)
            a_up_alone = (sa > k_disloc) and (abs(sb) < r_quieto)
            expensive = b_down_alone or a_up_alone

            if cheap and not expensive:
                entradas_largo[i] = True
                position = 1
                entry_spread = spread[i]
                dislocation_mag = abs(ret_a[i] - ret_b[i])
                bars_held = 0
            elif expensive and not cheap:
                entradas_corto[i] = True
                position = -1
                entry_spread = spread[i]
                dislocation_mag = abs(ret_a[i] - ret_b[i])
                bars_held = 0
        else:
            bars_held += 1
            move = spread[i] - entry_spread
            target = fade_frac * dislocation_mag

            if position == 1:
                if move >= target or bars_held >= hold_bars:
                    salidas_largo[i] = True
                    position = 0
            else:
                if (-move) >= target or bars_held >= hold_bars:
                    salidas_corto[i] = True
                    position = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto