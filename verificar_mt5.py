"""Corre el ciclo de verificación en MT5 sobre las estrategias que se le pidan.

    python verificar_mt5.py                      -> todas las que tengan port
    python verificar_mt5.py SEGU_xauusd_4h_...   -> solo esas

Para cada una: siembra sus datos como símbolo personalizado, corre la etapa 1
sobre ellos, concilia operación por operación contra el motor propio, y corre
la etapa 2 sobre el símbolo real del bróker con su spread y sus swaps.

Contra la etapa 2 NO se itera: su divergencia es un resultado (decisions/0059).
"""
import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd

from team_agent.agents.code_contract import compile_strategy
from team_agent.backtesting.engine import run_backtest
from team_agent.config.costs import cost_for
from team_agent.data.provider import SplitProvider
from team_agent.mt5 import conciliar as C
from team_agent.mt5 import metricas, seleccion, terminal, verificar
from team_agent.persistence.db import connect

ap = argparse.ArgumentParser()
ap.add_argument("ids", nargs="*")
ap.add_argument("--terminal", default="MetaTrader 5")
ap.add_argument("--salida", default="experiment/mt5_resultados.json")
a = ap.parse_args()

t = terminal.elegir(a.terminal)
terminal.instalar_fuentes(t, Path("mql5"))
datos = SplitProvider()

todas = []
for base in ("experiment", "experiment-claude"):
    todas += seleccion.aprobadas(connect(f"{base}/experiment.db"), Path(base))

con_port = {p.stem for p in Path("mql5/Experts").glob("*.mq5")}

# Pedir por id una estrategia SIN port no puede correr igual. Sin esta guarda el
# tester arranca, no encuentra experto, produce cero operaciones, y el resultado
# se escribe como "verificada y no pasa" — que es falso y peor que no tener el
# dato: la estrategia nunca se portó (decisions/0102).
if a.ids:
    sin_port = sorted(set(a.ids) - con_port)
    if sin_port:
        sys.exit(
            f"Sin port en mql5/Experts: {', '.join(sin_port)}.\n"
            "Escribir el .mq5 antes de verificar."
        )

elegidas = [x for x in todas if x.id in (set(a.ids) if a.ids else con_port)]
print(f"{len(elegidas)} estrategias con port disponible\n")

# El mapa de símbolos se comprueba ANTES de correr nada. Sin esto el fallo
# aparece al entrar en la etapa 2, cuando la etapa 1 —la cara, la que siembra el
# símbolo y corre el tester— ya se gastó: le pasó a BREA_xagusd_2h_0abd5775, que
# emparejó al 100% y murió después con KeyError: 'xagusd' (decisions/0102).
sin_mapeo = sorted({x.symbol for x in elegidas} - set(verificar.SIMBOLOS_BROKER))
if sin_mapeo:
    sys.exit(
        f"Falta el símbolo del bróker para: {', '.join(sin_mapeo)}.\n"
        "Añadirlos a team_agent/mt5/verificar.py:SIMBOLOS_BROKER, verificando "
        "antes el nombre contra la historia descargada del terminal."
    )

salida_json = Path(a.salida)
acumulado = json.loads(salida_json.read_text(encoding="utf-8")) if salida_json.exists() else {}

for apr in elegidas:
    print(f"{'=' * 74}\n{apr.id}  ·  {apr.symbol} {apr.timeframe}\n{apr.nombre[:70]}")
    try:
        # --- lo que dice nuestro motor -----------------------------------
        mod = compile_strategy(Path(apr.code_file).read_text(encoding="utf-8"))
        split = datos.get(apr.symbol, apr.timeframe)
        barras = pd.concat([split.in_sample, split.out_of_sample])
        e, x = mod.generate_signals(barras, **apr.params)
        bt = run_backtest(barras, e, x, apr.symbol, apr.timeframe)
        # La última operación puede cerrarse en la última barra porque el
        # motor liquida lo abierto al terminar el backtest. Esa salida no tiene
        # barra siguiente en la que ejecutarse y no es una señal: es el final
        # del periodo. MT5 tampoco la produce, así que queda fuera.
        py, cierres_forzados = [], 0
        for _, fila in bt.portfolio.trades.records_readable.iterrows():
            try:
                py.append(C.Operacion.desde_vectorbt(fila, barras.index))
            except ValueError:
                cierres_forzados += 1
        if cierres_forzados:
            print(f"  ({cierres_forzados} cierre(s) forzado(s) al final del "
                  f"backtest, fuera de comparacion)")
        desde, hasta = barras.index[0].normalize(), barras.index[-1].normalize() + pd.Timedelta(days=1)
        print(f"  python: {len(py)} operaciones")

        # --- etapa 1: nuestros datos --------------------------------------
        # Compilar SIEMPRE: el tester carga el .ex5 que encuentre, y un .mq5
        # editado sin recompilar corre la version anterior sin avisar.
        terminal.compilar(t, f"Experts/{apr.id}.mq5")
        custom = verificar.sembrar(t, apr.symbol, apr.timeframe, barras)
        params = {f"Inp{k.title().replace('_', '')}": v for k, v in apr.params.items()}
        csv1 = verificar.correr_etapa(
            t, experto=apr.id, simbolo=custom, timeframe=apr.timeframe,
            params=params, salida_csv=f"{apr.id}_e1.csv",
            desde=desde, hasta=hasta, etiqueta=f"{apr.id}_e1")
        e1 = verificar._operaciones_mt5(csv1, barras.index)
        # El tester adelanta el arranque para tener historia. Comparar contra
        # operaciones que el experto nunca pudo hacer mide su calentamiento,
        # no la fidelidad del port.
        arranque = verificar.inicio_efectivo(t, barras.index[0])
        py_comparable = [o for o in py if o.barra_senal_entrada >= arranque]
        saltadas = len(py) - len(py_comparable)
        res = C.conciliar(py_comparable, e1, barras.index)
        print(f"  etapa 1: {len(e1)} operaciones | emparejadas {res.pct_emparejadas:.2%} "
              f"| misma salida {res.pct_salida_coincide:.2%} | {res.diagnostico}")
        if saltadas:
            print(f"    ({saltadas} de python fuera de comparacion: el tester "
                  f"arranco en {arranque:%Y-%m-%d} por calentamiento)")

        # --- etapa 2: el bróker de verdad ---------------------------------
        real_sym = verificar.SIMBOLOS_BROKER[apr.symbol]
        # El contrato del símbolo real no es el del sembrado. En los cruces de
        # yen, el 100% de la equity sobre 100.000 de depósito pide 0,009 lotes y
        # el mínimo es 0,01: la corrida mediría el lote mínimo, no la estrategia.
        # Pasó en las tres de yen ya publicadas (decisions/0108).
        # El multiplicador de equity de la etapa 1 encoge el techo de lote: sin
        # el, una estrategia que dobla su cuenta topa el maximo al final.
        deposito2, aviso_dep = verificar.deposito_para(
            t, [(real_sym, 1.0, float(barras["close"].median()))],
            crecimiento=1.0 + max(0.0, float(bt.total_return)))
        if aviso_dep:
            print(f"    ¡{aviso_dep}!")
        csv2 = verificar.correr_etapa(
            t, experto=apr.id, simbolo=real_sym, timeframe=apr.timeframe,
            params=params, salida_csv=f"{apr.id}_e2.csv",
            desde=desde, hasta=hasta, etiqueta=f"{apr.id}_e2",
            deposito=deposito2)
        reales = verificar.barras_del_broker(t, real_sym, apr.timeframe, desde, hasta)
        # El P&L del CSV está en la divisa de cotización del símbolo real; el
        # factor lo pasa a divisa de cuenta. Vale 1 en los cotizados en USD.
        e2 = (verificar._operaciones_mt5(
                  csv2, reales.index, deposito=deposito2,
                  factor=verificar.factor_divisa_serie(
                      t, real_sym, apr.timeframe, reales.index))
              if len(reales) else [])
        print(f"  etapa 2: {len(e2)} operaciones sobre {real_sym} "
              f"({len(reales)} barras del bróker, {len(barras)} nuestras)")

        # --- métricas, siempre con el mismo código ------------------------
        fees = cost_for(apr.symbol).fees
        m_py = metricas.calcular(py, barras, apr.timeframe, fees)
        m_e1 = metricas.calcular(e1, barras, apr.timeframe, fees) if e1 else None
        # En la etapa 2 el tester ya cobró spread y swap: fees 0 o se cobra dos veces.
        m_e2 = metricas.calcular(e2, reales, apr.timeframe, 0.0) if e2 else None

        campos = [k for k in m_py.__dataclass_fields__
                  if isinstance(getattr(m_py, k), (int, float))]
        tabla = {k: [float(getattr(m_py, k)),
                     float(getattr(m_e1, k)) if m_e1 else None,
                     float(getattr(m_e2, k)) if m_e2 else None] for k in campos}

        c_py = metricas.curva_equity(py, barras, fees)
        idx = c_py.index[:: max(1, len(c_py) // 380)]
        c_e1 = metricas.curva_equity(e1, barras, fees).reindex(idx, method="ffill") if e1 else None
        c_e2 = metricas.curva_equity(e2, reales, 0.0).reindex(idx, method="ffill") if e2 else None


        # --- la curva que vio MT5, con swap y comisión ---------------------
        # Es la única coherente para la etapa 2: el P&L reconstruido desde los
        # precios no ve la financiación, y en los cruces de yen el carry aporta
        # más que el precio (decisions/0113).
        cur_br, met_br = None, None
        if len(reales) and csv2.exists():
            from team_agent.mt5 import curva_broker as CB
            # Con el valor por lote de cada símbolo, el lector CONTRASTA el
            # beneficio contra el movimiento de precio y devuelve vacío si no
            # cuadra. Sin dato es mejor que con un dato falso: aguas abajo eso
            # apaga la curva del bróker en vez de dibujar una mentira.
            cierres = CB.cierres_desde_csv(pd.read_csv(csv2),
                                           verificar.valor_por_lote(t, [real_sym]))
            # Una corrida vieja sin la columna `resultado` devuelve lista vacía
            # y esto se queda en None sin romper nada.
            if cierres:
                cierres = [c for c in cierres if c.barra in reales.index]
                serie = CB.curva_broker(cierres, reales.index, deposito2)
                met_br = CB.resumen_broker(cierres, reales.index, apr.timeframe, deposito2)
                cur_br = serie.reindex(idx, method="ffill")

        acumulado[apr.id] = {
            "nombre": apr.nombre, "simbolo": apr.symbol.upper(), "tf": apr.timeframe,
            "brokerSimbolo": real_sym,
            "emparejadas": res.pct_emparejadas, "salida": res.pct_salida_coincide,
            "pasa": bool(res.pct_emparejadas >= verificar.PUERTA_EMPAREJADAS
                         and res.pct_salida_coincide >= verificar.PUERTA_SALIDA),
            "nPy": len(py), "nPyComparable": len(py_comparable),
            "saltadasPorCalentamiento": saltadas, "arranqueTester": str(arranque),
            "nE1": len(e1), "nE2": len(e2),
            "nBarrasPy": len(barras), "nBarrasBroker": int(len(reales)),
            "depositoEtapa2": deposito2, "avisoDeposito": aviso_dep,
            "metricas": tabla,
            "metricasBroker": (None if met_br is None else
                               {k: (None if not isinstance(v, (int, float)) else float(v))
                                for k, v in met_br.__dict__.items()}),
            "curva": [[d.strftime("%Y-%m-%d"),
                       round(float(c_py.get(d, float("nan"))), 4),
                       round(float(c_e1.get(d, float("nan"))), 4) if c_e1 is not None else None,
                       round(float(c_e2.get(d, float("nan"))), 4) if c_e2 is not None else None,
                       round(float(cur_br.get(d, float("nan"))), 4) if cur_br is not None else None]
                      for d in idx],
        }
        marca = "PASA" if acumulado[apr.id]["pasa"] else "NO PASA"
        print(f"  {marca} la puerta | Sharpe {tabla['sharpe_ratio'][0]:.3f} "
              f"-> e1 {tabla['sharpe_ratio'][1]} -> e2 {tabla['sharpe_ratio'][2]}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=3)
        acumulado[apr.id] = {"nombre": apr.nombre, "error": f"{type(exc).__name__}: {exc}"}

    salida_json.write_text(json.dumps(acumulado, ensure_ascii=False), encoding="utf-8")

print(f"\nresultados en {salida_json}")
