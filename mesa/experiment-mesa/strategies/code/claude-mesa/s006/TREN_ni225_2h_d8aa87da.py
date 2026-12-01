import numpy as np
import pandas as pd

PARAM_SPACE = {
    "w_floor": (5, 60, "int"),
    "w_ctx": (12, 400, "int"),
    "w_exit": (10, 120, "int"),
    "hold_max": (40, 350, "int"),
}


def _compute_components(df, w_floor, w_ctx, w_exit):
    """Calcula los agregados continuos, excluyendo del calculo de ventanas
    las barras cuya hora del broker es 00:00 (no operables). Todo se mide
    exclusivamente con informacion pasada (rolling hacia atras, sin shift
    negativo ni centrado)."""
    idx = df.index
    hour = idx.hour
    tradable_arr = hour != 0
    tradable = pd.Series(tradable_arr, index=idx)

    sub_idx = idx[tradable_arr]
    low_s = df.loc[sub_idx, "low"]
    high_s = df.loc[sub_idx, "high"]
    close_s = df.loc[sub_idx, "close"]

    # Suelo mas alto de la ventana (incluye la barra actual)
    L_max = low_s.rolling(window=w_floor, min_periods=w_floor).max()
    # Techo de la misma ventana (incluye la barra actual)
    H_max = high_s.rolling(window=w_floor, min_periods=w_floor).max()
    # Contexto ordinal: minimo reciente vs minimo de la ventana contigua anterior
    M_rec = low_s.rolling(window=w_ctx, min_periods=w_ctx).min()
    M_ant = low_s.shift(w_ctx).rolling(window=w_ctx, min_periods=w_ctx).min()
    # Umbral de arrastre: minimo de los w_exit cierres ANTERIORES (sin la barra actual)
    prev_close_min = close_s.shift(1).rolling(window=w_exit, min_periods=w_exit).min()

    L_max_full = L_max.reindex(idx)
    H_max_full = H_max.reindex(idx)
    M_rec_full = M_rec.reindex(idx)
    M_ant_full = M_ant.reindex(idx)
    prev_close_min_full = prev_close_min.reindex(idx)

    return tradable, L_max_full, H_max_full, M_rec_full, M_ant_full, prev_close_min_full


def indicators(df, w_floor, w_ctx, w_exit, hold_max):
    tradable, L_max, H_max, M_rec, M_ant, prev_close_min = _compute_components(
        df, w_floor, w_ctx, w_exit
    )

    out = pd.DataFrame(index=df.index)
    out["tradable"] = tradable.astype(float)
    out["L_max_floor"] = L_max
    out["H_max_floor"] = H_max
    out["M_rec_ctx"] = M_rec
    out["M_ant_ctx"] = M_ant
    out["ctx_gap"] = M_rec - M_ant
    out["prev_close_min_exit"] = prev_close_min
    out["floor_is_window_max"] = (df["low"] == L_max).astype(float)
    out["high_below_ceiling"] = (df["high"] < H_max).astype(float)
    return out


def generate_signals(df, w_floor, w_ctx, w_exit, hold_max):
    n = len(df)
    tradable, L_max, H_max, M_rec, M_ant, prev_close_min = _compute_components(
        df, w_floor, w_ctx, w_exit
    )

    low = df["low"].to_numpy()
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()

    tradable_arr = tradable.to_numpy()
    L_max_arr = L_max.to_numpy()
    H_max_arr = H_max.to_numpy()
    M_rec_arr = M_rec.to_numpy()
    M_ant_arr = M_ant.to_numpy()
    prev_close_min_arr = prev_close_min.to_numpy()

    cond1 = low == L_max_arr
    cond2 = high < H_max_arr
    cond3 = M_rec_arr > M_ant_arr
    valid_mask = (
        ~np.isnan(L_max_arr)
        & ~np.isnan(H_max_arr)
        & ~np.isnan(M_rec_arr)
        & ~np.isnan(M_ant_arr)
    )
    entry_cond = cond1 & cond2 & cond3 & valid_mask & tradable_arr

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position = False
    bars_held = 0
    pending_exit = False

    for i in range(n):
        is_tradable_i = tradable_arr[i]

        if position:
            if pending_exit:
                # Cierre forzado: la condicion se cumplio en la barra de
                # medianoche anterior y se ejecuta ahora, al cierre de
                # la barra siguiente, sin reevaluar condiciones.
                exits[i] = True
                position = False
                pending_exit = False
                continue

            bars_held += 1

            cond_exit = False
            thr = prev_close_min_arr[i]
            if not np.isnan(thr) and close[i] < thr:
                cond_exit = True
            if bars_held >= hold_max:
                cond_exit = True

            if cond_exit:
                if is_tradable_i:
                    exits[i] = True
                    position = False
                else:
                    pending_exit = True
        else:
            if is_tradable_i and entry_cond[i]:
                entries[i] = True
                position = True
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s