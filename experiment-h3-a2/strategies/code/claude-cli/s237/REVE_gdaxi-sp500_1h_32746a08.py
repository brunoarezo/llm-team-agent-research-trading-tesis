import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_mov": (0.5, 3.0, "float"),
    "d_in": (0.001, 0.02, "float"),
    "conv_frac": (0.2, 0.9, "float"),
    "hold_max": (2, 12, "int"),
}

BETA_REF = 1.0


def _session_marks(idx):
    """
    Devuelve, para cada barra, tres marcas booleanas basadas en la hora local
    del índice (se asume tz-naive en hora CET/CEST, como suelen venir los
    históricos de brokers europeos):
      - is_last_eu_close: última barra de la sesión europea (hora >= 16 y < 17.5, aprox cierre 17:30 CET)
      - is_pre_open: última barra cerrada antes de la apertura europea (hora < 9)
      - is_first_eu_open: primera barra ya cerrada de la sesión europea (hora >= 9 y < 10)
    Al no poder usar información futura, estas marcas dependen solo del sello
    temporal de la propia barra.
    """
    hours = idx.hour + idx.minute / 60.0
    is_eu_session = (hours >= 9.0) & (hours < 17.5)
    is_first_eu_open = (hours >= 9.0) & (hours < 10.0)
    is_last_eu_hour = (hours >= 16.0) & (hours < 17.5)
    return is_eu_session, is_first_eu_open, is_last_eu_hour


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, n_atr, k_mov, d_in, conv_frac, hold_max):
    # df_a = gdaxi, df_b = sp500
    dax, sp, idx = _align(df_a, df_b)

    is_eu_session, is_first_eu_open, is_last_eu_hour = _session_marks(idx)

    close_dax = dax["close"]
    close_sp = sp["close"]

    # ATR% del sp500 (solo con datos de la propia barra y anteriores)
    high = sp["high"]
    low = sp["low"]
    prev_close = close_sp.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr_pct = atr / close_sp

    # Última marca de cierre de sesión europea conocida (propagada hacia
    # adelante, sin mirar al futuro): guardamos el precio de cierre en la
    # última barra marcada como cierre de sesión europea y lo mantenemos
    # constante hasta que aparezca uno nuevo.
    eu_close_price_dax = close_dax.where(is_last_eu_hour).ffill()
    eu_close_price_sp = close_sp.where(is_last_eu_hour).ffill()

    # Se considera "noche" el tramo fuera de sesión europea. El retorno
    # nocturno acumulado se mide respecto al último cierre europeo conocido,
    # y solo tiene sentido fuera de sesión europea o en la primera barra de
    # la nueva sesión (que es donde se evalúa/ejecuta la entrada).
    r_sp = (close_sp / eu_close_price_sp) - 1.0
    r_dax = (close_dax / eu_close_price_dax) - 1.0

    d = r_dax - BETA_REF * r_sp

    mov_threshold = k_mov * atr_pct
    regime_ok = r_sp.abs() > mov_threshold

    out = pd.DataFrame(index=idx)
    out["r_sp"] = r_sp
    out["r_dax"] = r_dax
    out["d"] = d
    out["atr_pct"] = atr_pct
    out["mov_threshold"] = mov_threshold
    out["regime_ok"] = regime_ok
    out["is_first_eu_open"] = is_first_eu_open
    out["is_last_eu_hour"] = is_last_eu_hour
    out["is_eu_session"] = is_eu_session
    return out


def generate_signals(df_a, df_b, n_atr, k_mov, d_in, conv_frac, hold_max):
    ind = indicators(df_a, df_b, n_atr, k_mov, d_in, conv_frac, hold_max)
    idx = ind.index
    n = len(idx)

    d = ind["d"].to_numpy()
    regime_ok = ind["regime_ok"].to_numpy()
    is_first_eu_open = ind["is_first_eu_open"].to_numpy()
    is_last_eu_hour = ind["is_last_eu_hour"].to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_d = np.nan
    bars_in_trade = 0

    for i in range(n):
        di = d[i]
        valid = not (math.isnan(di) if isinstance(di, float) else False)
        if valid:
            valid = not np.isnan(di)

        if position == 0:
            # Solo se evalúa la entrada en la primera barra cerrada de la
            # sesión europea, en régimen de movimiento real.
            if is_first_eu_open[i] and valid and regime_ok[i]:
                if di < -d_in:
                    entries_long[i] = True
                    position = 1
                    entry_d = di
                    bars_in_trade = 0
                elif di > d_in:
                    entries_short[i] = True
                    position = -1
                    entry_d = di
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            do_exit = False

            if valid and not np.isnan(entry_d) and entry_d != 0.0:
                # Fracción del hueco recuperada respecto al valor de entrada.
                recovered_frac = 1.0 - (di / entry_d)
                if position == 1 and recovered_frac >= conv_frac:
                    do_exit = True
                elif position == -1 and recovered_frac >= conv_frac:
                    do_exit = True

            if bars_in_trade >= hold_max:
                do_exit = True

            if is_last_eu_hour[i]:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_d = np.nan
                bars_in_trade = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short