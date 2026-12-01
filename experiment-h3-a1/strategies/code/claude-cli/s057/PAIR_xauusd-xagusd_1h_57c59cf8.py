import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb": (20, 120, "int"),
    "z_in": (0.8, 3.0, "float"),
    "z_out": (0.1, 1.2, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "max_hold": (10, 150, "int"),
}

# Constantes fijas del filtro macro y de sesión (no son parámetros libres)
F_MACRO = 24          # barras para medir el impulso direccional del oro
ATR_WINDOW = 14        # ventana del ATR del oro
K_MACRO = 3.0           # multiplicador del ATR para considerar "impulso fuerte"
SESSION_START_HOUR = 12  # inicio franja solapamiento Europa-América (hora del índice)
SESSION_END_HOUR = 16    # fin franja solapamiento Europa-América (hora del índice)


def _compute_core(df_a, df_b, lb):
    close_a = df_a["close"]
    close_b = df_b["close"]

    logret_a = np.log(close_a).diff()
    logret_b = np.log(close_b).diff()

    cumret_a = logret_a.rolling(lb).sum()
    cumret_b = logret_b.rolling(lb).sum()

    spread = cumret_a - cumret_b
    spread_mean = spread.rolling(lb).mean()
    spread_std = spread.rolling(lb).std()
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    ret_gold_macro = np.log(close_a) - np.log(close_a.shift(F_MACRO))

    high_a = df_a["high"]
    low_a = df_a["low"]
    prev_close_a = close_a.shift(1)
    tr = pd.concat(
        [
            (high_a - low_a),
            (high_a - prev_close_a).abs(),
            (low_a - prev_close_a).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_gold = tr.rolling(ATR_WINDOW).mean()
    atr_pct = atr_gold / close_a

    macro_margin = (K_MACRO * atr_pct) - ret_gold_macro.abs()

    hours = pd.Series(df_a.index.hour, index=df_a.index)
    in_session = ((hours >= SESSION_START_HOUR) & (hours <= SESSION_END_HOUR)).astype(int)

    out = pd.DataFrame(index=df_a.index)
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["ret_gold_macro"] = ret_gold_macro
    out["atr_gold"] = atr_gold
    out["atr_pct"] = atr_pct
    out["macro_margin"] = macro_margin
    out["in_session"] = in_session
    return out


def indicators(df_a, df_b, lb, umbral_z=None, z_in=None, z_out=None, z_stop=None, max_hold=None):
    return _compute_core(df_a, df_b, lb)


def generate_signals(df_a, df_b, lb, z_in, z_out, z_stop, max_hold):
    ind = _compute_core(df_a, df_b, lb)

    n = len(df_a)
    z_list = ind["zscore"].tolist()
    macro_list = ind["macro_margin"].tolist()
    session_list = ind["in_session"].tolist()

    eff_z_stop = z_stop if z_stop > z_in else (z_in + 0.5)

    long_entry = [False] * n
    long_exit = [False] * n
    short_entry = [False] * n
    short_exit = [False] * n

    position = 0
    bars_in_trade = 0
    long_blocked = False
    short_blocked = False
    prev_sign = 0

    for i in range(n):
        zi = z_list[i]

        if zi is None or (isinstance(zi, float) and np.isnan(zi)):
            prev_sign = 0
            continue

        sign = 1 if zi > 0 else (-1 if zi < 0 else 0)
        crossed_zero = (prev_sign != 0) and (sign != 0) and (sign != prev_sign)
        if crossed_zero:
            long_blocked = False
            short_blocked = False
        prev_sign = sign

        macro_val = macro_list[i]
        macro_ok = (macro_val is not None) and (not (isinstance(macro_val, float) and np.isnan(macro_val))) and (macro_val > 0)
        session_ok = session_list[i] == 1
        filt_ok = macro_ok and session_ok

        exited_this_bar = False

        if position == 1:
            bars_in_trade += 1
            if (abs(zi) <= z_out) or (zi <= -eff_z_stop) or (bars_in_trade >= max_hold):
                long_exit[i] = True
                position = 0
                bars_in_trade = 0
                long_blocked = True
                exited_this_bar = True
        elif position == -1:
            bars_in_trade += 1
            if (abs(zi) <= z_out) or (zi >= eff_z_stop) or (bars_in_trade >= max_hold):
                short_exit[i] = True
                position = 0
                bars_in_trade = 0
                short_blocked = True
                exited_this_bar = True

        if position == 0 and not exited_this_bar:
            if filt_ok and (not long_blocked) and (zi < -z_in):
                long_entry[i] = True
                position = 1
                bars_in_trade = 0
            elif filt_ok and (not short_blocked) and (zi > z_in):
                short_entry[i] = True
                position = -1
                bars_in_trade = 0

    idx = df_a.index
    entradas_largo = pd.Series(long_entry, index=idx)
    salidas_largo = pd.Series(long_exit, index=idx)
    entradas_corto = pd.Series(short_entry, index=idx)
    salidas_corto = pd.Series(short_exit, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto