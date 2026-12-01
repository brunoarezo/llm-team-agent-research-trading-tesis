import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (5, 45, "int"),
    "vol_win": (40, 150, "int"),
    "entrada": (1.2, 3.5, "float"),
    "hold_max": (6, 48, "int"),
}


def _score(df_a, df_b, lookback, vol_win):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    d = s - s.shift(lookback)
    diffs = s.diff()
    vol = diffs.rolling(window=vol_win, min_periods=vol_win).std() * math.sqrt(lookback)
    score = d / vol.replace(0.0, np.nan)
    return s, d, vol, score


def indicators(df_a, df_b, lookback, vol_win, entrada, hold_max):
    s, d, vol, score = _score(df_a, df_b, lookback, vol_win)
    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["delta"] = d
    out["vol"] = vol
    out["score"] = score
    out["umbral_sup"] = entrada
    out["umbral_inf"] = -entrada
    return out


def generate_signals(df_a, df_b, lookback, vol_win, entrada, hold_max):
    _, _, _, score = _score(df_a, df_b, lookback, vol_win)

    n = len(score)
    entradas_largo = pd.Series(False, index=score.index)
    salidas_largo = pd.Series(False, index=score.index)
    entradas_corto = pd.Series(False, index=score.index)
    salidas_corto = pd.Series(False, index=score.index)

    score_vals = score.to_numpy()
    prev_score = np.roll(score_vals, 1)
    prev_score[0] = np.nan

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        sc = score_vals[i]
        psc = prev_score[i]

        if np.isnan(sc):
            continue

        if position == 0:
            if sc < -entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif sc > entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            cross_up = (not np.isnan(psc)) and psc < 0 and sc >= 0
            cross_down = (not np.isnan(psc)) and psc > 0 and sc <= 0

            if position == 1:
                if cross_up or bars_in_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if cross_down or bars_in_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto