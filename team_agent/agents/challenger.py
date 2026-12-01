"""[6] Challenger — rol adversarial: busca razones para rechazar la estrategia.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md §4.[6], con la
corrección de decisions/0009.

ES LA CONTRIBUCIÓN ACADÉMICA #2 Y POR ESO IMPORTA CÓMO SE ALIMENTA
    Ningún sistema multi-agente de trading publicado hasta 2025 —ni el repo
    preview, que lleva cuatro meses en producción— tiene un rol adversarial
    dedicado a refutar la estrategia. Que sea original obliga a que esté bien
    hecho.

    Recibe el `ValidationReport` y **no** el `EvaluatorOutput`. Dos motivos:

    1. Sin él no podría responder cuatro de sus seis preguntas. Con solo la
       salida del Optimizer no hay nada sobre régimen, costes, concentración ni
       decay, así que solo podría producir prosa plausible.
    2. Si leyera la narrativa del Evaluator, dejaría de ser independiente: el
       debate adversarial se convertiría en un comentario sobre la opinión
       ajena.

    Ambos ven los mismos números al mismo tiempo, y cada uno razona por su
    cuenta. Es lo que hace que el Risk Manager reciba dos lecturas y no una
    repetida.

EL INSTRUMENTO SE LE DICE; LA "CONCENTRACIÓN POR ACTIVO" NO
    Son dos cosas distintas que estaban mezcladas en el mismo dato, y separarlas
    importa (decisions/0036).

    La **concentración por activo** no es un criterio aquí: cuando el Challenger
    actúa no hay portfolio todavía, se juzga una estrategia suelta sobre un solo
    instrumento, y `pnl_share_by_asset` vale `{simbolo: 1.0}` para todas,
    siempre. Presentarlo como concentración era una tautología con forma de
    criterio. Cobra sentido en el Portfolio Creator, al agregar varias.

    **Saber qué instrumento se midió sí importa, y mucho.** Es lo que le permite
    detectar que la estrategia declarada y el backtest no hablan del mismo
    mercado. Ocurrió: una tesis sobre estructura temporal de futuros del VIX y
    otra sobre la curva 2s10s se evaluaron sobre oro, dieron Sharpe de 1,35 y
    1,13, y el Challenger dictaminó que las cifras no describen la estrategia
    declarada y no son evidencia de nada. Tenía razón — el código calculaba
    "contango" a partir del precio del oro.

    Ese fue el rol adversarial cazando un defecto del andamiaje que ningún gate
    determinista podía ver, porque todos ellos miden la serie sin preguntarse si
    es la serie correcta.
"""

from __future__ import annotations

import json
from dataclasses import replace

from team_agent.agents.coder import LLMClient
from team_agent.backtesting.sondas import ResultadoSonda
from team_agent.config.debate import ModoDebate, pide_objecion
from team_agent.llm.structured import StructuredResult, ask_structured
from team_agent.schemas.evaluation import (
    ChallengerOutput,
    DictamenAdversarial,
    ObjecionFalsable,
    ValidationReport,
)
from team_agent.schemas.strategy import OptimizerOutput


def _bloque_direccion(report: ValidationReport) -> str:
    """Qué se le puede leer al reparto del PnL entre largos y cortos.

    Antes decía siempre "ganar solo en una dirección puede ser la tendencia del
    activo disfrazada de señal". Medido sobre 73 estrategias evaluadas, el 81%
    tiene el PnL en una sola dirección y **las tres aprobadas son 100% largas**:
    la pista argumentaba en contra de todo lo que el equipo había aprobado
    (decisions/0058).

    Una estrategia que solo compra tiene el 100% del PnL en largos por
    construcción. Eso describe su diseño, no un defecto, y no es evidencia de
    nada. La pregunta legítima que había detrás —¿es la deriva del activo
    disfrazada de señal?— ya la responden con precisión dos cifras que están en
    este mismo prompt: la referencia sin habilidad y el monkey test.

    El reparto sí informa cuando la estrategia **opera en las dos
    direcciones** y gana en una sola: ahí la pata perdedora está restando y la
    tesis solo se sostiene por la otra.
    """
    reparto = report.pnl_share_by_direction or {}
    linea = f"  reparto del PnL entre largos y cortos: {json.dumps(reparto)}"

    if len(reparto) <= 1:
        lado = next(iter(reparto), "una sola dirección")
        return "\n".join([
            linea,
            f"  Opera en una sola dirección ({lado}), así que ese 100% es su diseño,",
            "  no un hallazgo: NO lo cuentes como concentración. Si lo que sospechas",
            "  es que solo está capturando la deriva del activo, la respuesta está en",
            "  la referencia sin habilidad y en el monkey test de más arriba, que",
            "  miden exactamente eso.",
        ])

    mayor = max(reparto.values())
    if mayor >= 0.85:
        return "\n".join([
            linea,
            "  Opera en las dos direcciones y sin embargo casi todo el beneficio sale",
            "  de una: la otra pata está restando, y conviene preguntarse si la tesis",
            "  se sostiene o si sobra media estrategia.",
        ])
    return linea


def _evidencia(report: ValidationReport) -> str:
    """Traduce el informe a los seis puntos del checklist.

    Cada línea responde a una pregunta concreta: sin esta correspondencia el
    modelo tendería a comentar los números en general en lugar de buscar
    motivos de rechazo.
    """
    def num(valor, formato="{:.3f}", ausente="no disponible"):
        return ausente if valor is None else formato.format(valor)

    ventanas = (
        f"{report.wf_profitable_windows}/{report.wf_total_windows}"
        if report.wf_total_windows
        else "no disponible"
    )
    direccion = _bloque_direccion(report)
    return f"""SOBREAJUSTE
  ancho de meseta: {num(report.plateau_width, "{:.0%}")} de la malla supera el piso
  R² de la curva de equity: {num(report.wf_equity_r2)}  (1.0 = ganancia regular; bajo = todo salió de unas pocas operaciones)
  Deflated Sharpe: {num(report.deflated_sharpe)} tras {report.n_optimizer_trials} configuraciones probadas
  Sharpe que cabría esperar por azar con esos ensayos: {num(report.expected_max_sharpe_by_chance)}

DEPENDENCIA DE RÉGIMEN
  ventanas rentables: {ventanas}

FRAGILIDAD A COSTES
  Sharpe con costes 1x: {num(report.sharpe_at_1x_costs, "{:.2f}")}
  Sharpe con costes 1.5x: {num(report.sharpe_at_1_5x_costs, "{:.2f}")}
  Sharpe con costes 2x: {num(report.sharpe_at_2x_costs, "{:.2f}")}

FRENTE A NO HACER NADA
  tiempo dentro del mercado: {num(report.tiempo_en_mercado, "{:.0%}")}
  Sharpe de la estrategia: {num(report.sharpe_at_1x_costs, "{:.2f}")}
  Sharpe de comprar y mantener el mismo activo: {num(report.sharpe_referencia, "{:.2f}")}
  Sharpe que daría ENTRAR AL AZAR con esa misma exposición: {num(report.sharpe_sin_habilidad, "{:.2f}")}
  caída máxima de la estrategia: {num(report.dd_estrategia, "{:.1%}")}
  caída máxima de comprar y mantener: {num(report.dd_referencia, "{:.1%}")}

  La comparación que dice si hay habilidad es contra **entrar al azar con la
  misma exposición**, no contra el activo entero: una estrategia dentro del
  mercado la mitad del tiempo acumula la mitad del retorno pero solo la raíz de
  la mitad de la volatilidad, así que exigirle el Sharpe completo del activo es
  pedirle habilidad positiva solo para empatar.

  Un retorno menor que el del activo no la descalifica si a cambio reduce la
  caída máxima: eso es reducir riesgo, y es una forma legítima de aportar.

INSTRUMENTO SOBRE EL QUE SE MIDIÓ TODO LO ANTERIOR
  {" y ".join(report.pnl_share_by_asset) or "desconocido"}
  Si la estrategia declarada opera otro activo, otro mercado o varios a la vez,
  las cifras de arriba no describen la tesis y no son evidencia de nada.

CONCENTRACIÓN POR DIRECCIÓN
{direccion}

LOOKAHEAD
  columnas que usan datos futuros: {report.lookahead_columns or "ninguna"}

DECAY
  pendiente de la equity por operación: {num(report.wf_slope_per_trade)}
  monkey test: p = {num(report.monkey_p_value)} sobre {report.monkey_n_samples} estrategias aleatorias
  (p alto = el azar reproduce este resultado con facilidad)"""


_MENU_DE_SONDAS = """

ADEMÁS, DECLARA QUÉ TE HARÍA RETIRAR TU OBJECIÓN
Se va a correr una medición sobre esta misma estrategia y el resultado va a
volver a ti. Elige cuál, y di de antemano qué número te haría retirar la
objeción. Comprometerte antes de ver el resultado es lo que hace que esto valga
algo.

  subperiodo
    Parte el tramo de evaluación en `parametro` trozos (2 a 4) y devuelve el
    Sharpe del PEOR de ellos. Sirve para dependencia de régimen.
  sin_mejores_operaciones
    Quita las `parametro` operaciones más rentables (1 a 5) y devuelve el Sharpe
    resultante. Sirve para saber si todo salió de unas pocas operaciones.
  retardo_de_ejecucion
    Ejecuta con una barra más de retraso y devuelve el Sharpe. No lleva
    parámetro. Sirve para saber si la estrategia es implementable.

Las tres devuelven un Sharpe anualizado, comparable con los de arriba.

En `objecion` pon: el `eje` en disputa (sobreajuste, regimen, costes,
concentracion, lookahead o decay), la `sonda`, su `parametro`, el `umbral`, y la
`direccion` —`por_encima` si tu objeción queda refutada cuando el valor SUPERA
el umbral, `por_debajo` si queda refutada cuando NO llega—, más el `enunciado`
en una frase.

Si tu objeción no se resuelve con ninguna de las tres, deja `objecion` en null.
No fuerces una prueba que no responde a lo que te preocupa."""


def build_prompt(
    optimizer_output: OptimizerOutput,
    report: ValidationReport,
    modo_debate: ModoDebate = "una_pasada",
) -> str:
    """Idéntico para los cuatro equipos (decisions/0004).

    El defecto es `una_pasada` a propósito: una llamada sin el argumento
    produce exactamente el prompt con el que corrieron las 49 sesiones
    anteriores.
    """
    base = f"""Tu tarea es encontrar RAZONES PARA RECHAZAR esta estrategia de trading.

No la evalúes de forma equilibrada: tu papel es adversarial. Otro agente ya se
ocupa de medir sus virtudes. Si la estrategia es sólida, dilo, pero solo después
de haber buscado en serio dónde falla.

ESTRATEGIA
  {optimizer_output.strategy_idea.name}
  Tipo: {optimizer_output.strategy_idea.type}
  Entrada: {optimizer_output.strategy_idea.entry_condition}
  Salida: {optimizer_output.strategy_idea.exit_condition}
  Parámetros elegidos: {optimizer_output.best_params}
  Sharpe dentro de muestra: {optimizer_output.insample_sharpe:.2f}
  Sharpe fuera de muestra: {optimizer_output.outsample_sharpe:.2f}

EVIDENCIA MEDIDA
{_evidencia(report)}

Evalúa cada uno de los seis riesgos como "HIGH", "MEDIUM" o "LOW", apoyándote en
los números de arriba y no en impresiones generales. Después emite un veredicto:
  STRONG_REJECT — hay un defecto que invalida la estrategia
  WEAK_REJECT   — hay dudas serias pero no concluyentes
  NEUTRAL       — no encuentras motivos claros en ninguna dirección
  SUPPORT       — buscaste fallos y la estrategia resiste

`key_argument` debe ser tu objeción más fuerte en una sola frase, o el motivo por
el que no encontraste ninguna."""

    return base + _MENU_DE_SONDAS if pide_objecion(modo_debate) else base


def _veredicto_de_la_sonda(objecion: ObjecionFalsable,
                           resultado: ResultadoSonda,
                           refutada: bool | None) -> str:
    """Le devuelve al Challenger su propio criterio, ya resuelto."""
    if refutada is None:
        return (
            "  no se pudo medir: la sonda no devolvió una cifra utilizable\n"
            f"  ({resultado.resumen})\n"
            "  Tu objeción no queda refutada por esto. Tampoco confirmada.")

    lado = "por encima" if objecion.direccion == "por_encima" else "por debajo"
    return (
        f"  Tu criterio: retirabas la objeción si el valor quedaba {lado} de "
        f"{objecion.umbral}\n"
        f"  Valor medido: {resultado.valor:.2f}\n"
        f"  Tu criterio {'se cumplió' if refutada else 'NO se cumplió'}.")


def _cierre_segun_veredicto(refutada: bool | None) -> str:
    """Qué decirle al Challenger, según si su propio criterio se cumplió.

    Una objeción no medida (`refutada is None`) no puede recibir la misma
    instrucción de "retira si se cumplió": no se cumplió ni dejó de cumplirse,
    así que el texto no debe mencionar "se cumplió" en absoluto.
    """
    if refutada is None:
        return (
            "La sonda no midió nada utilizable: tu objeción no queda ni "
            "confirmada ni refutada, y sigue en pie tal como estaba.")
    if refutada:
        return (
            "Lo honesto es retirar la objeción: lo dijiste antes de ver el "
            "número. Sostenerla igual solo se justifica si encuentras en la "
            "medición algo que no habías previsto, y entonces dilo en "
            "`key_argument`.")
    return "Tu objeción se sostiene y ahora tiene respaldo medido."


def build_prompt_ronda2(
    optimizer_output: OptimizerOutput,
    report: ValidationReport,
    objecion: ObjecionFalsable,
    resultado: ResultadoSonda,
    refutada: bool | None,
) -> str:
    """La segunda ronda: el Challenger frente a la medición que él pidió.

    NO recibe la narrativa del Evaluator (decisions/0023). Lo único nuevo
    respecto de la ronda 1 es el número, que ambos roles ven por igual.

    ARRANCA CON EL PROMPT DE LA RONDA 1 ENTERO, Y NO ES DECORACIÓN
        `ask_structured` hace una llamada sin estado: no hay hilo que arrastre
        la ronda 1, así que lo que no vaya aquí el modelo no lo tiene. Como se
        le vuelve a pedir el dictamen COMPLETO —los seis riesgos y el
        veredicto—, sin la evidencia calificaría `cost_fragility_risk` sin una
        cifra de costes delante, y de este veredicto salen el auto-veto y la
        tasa de retractación de decisions/0095. Es lo mismo que hace
        `evaluator.build_prompt_ronda2`.

        Se llama con el `modo_debate` por defecto (`una_pasada`) a propósito:
        eso deja fuera el menú de sondas. La prueba ya se corrió y no se corre
        una segunda.
    """
    return f"""{build_prompt(optimizer_output, report)}

AHORA HAY UN DATO MÁS QUE NO TENÍAS: la prueba que tú mismo pediste ya se
corrió.

TU OBJECIÓN
  {objecion.enunciado}
  Eje: {objecion.eje}

LA MEDICIÓN QUE PEDISTE ({objecion.sonda})
  {resultado.resumen}

{_veredicto_de_la_sonda(objecion, resultado, refutada)}

Vuelve a emitir tu dictamen completo —los seis riesgos y el veredicto— a la luz
de esto.

{_cierre_segun_veredicto(refutada)}

Deja `objecion` en null: la prueba ya se corrió y no se corre una segunda."""


def run_challenger(
    optimizer_output: OptimizerOutput,
    validation_report: ValidationReport,
    llm: LLMClient,
    modo_debate: ModoDebate = "una_pasada",
) -> StructuredResult:
    """Devuelve un `ChallengerOutput` dentro de `StructuredResult`.

    Si el modelo no consigue producir la estructura pedida, el resultado llega
    con `ok=False`: el Risk Manager debe tratar la ausencia de dictamen
    adversarial como información, no como aprobación tácita.

    EL MODELO PEDIDO DEPENDE DEL BRAZO, Y ESO ES PARTE DEL PROMPT
        `ask_structured` pega al final del prompt el esquema renderizado del
        modelo que se le pasa. Pedir `ChallengerOutput` en `una_pasada` metería
        el sub-esquema entero de `ObjecionFalsable` —las tres sondas, el
        umbral, la dirección— en el prompt de la condición de referencia, que
        por texto no menciona nada de eso. El brazo dejaría de ser comparable
        con las 49 sesiones ya corridas y el ablation mediría el cambio de
        prompt en vez del debate. Por eso `una_pasada` pide
        `DictamenAdversarial`, cuyo esquema es idéntico al de antes de 0095.

        Hacia fuera no se nota: el dictamen vuelve envuelto en un
        `ChallengerOutput` con `objecion=None`, así que el tipo de retorno es
        el mismo en los dos brazos.
    """
    resultado = ask_structured(
        llm,
        build_prompt(optimizer_output, validation_report, modo_debate),
        ChallengerOutput if pide_objecion(modo_debate) else DictamenAdversarial,
    )
    if resultado.value is None or isinstance(resultado.value, ChallengerOutput):
        return resultado
    # `replace` y no una mutación: `format_failures` y `problems` son datos del
    # análisis (tasa de fallo de formato por equipo) y tienen que viajar
    # intactos.
    return replace(
        resultado,
        value=ChallengerOutput(**resultado.value.model_dump(), objecion=None),
    )


def run_challenger_ronda2(
    optimizer_output: OptimizerOutput,
    report: ValidationReport,
    objecion: ObjecionFalsable,
    resultado: ResultadoSonda,
    refutada: bool | None,
    llm: LLMClient,
) -> StructuredResult:
    """Si falla el formato, el llamador conserva el veredicto de la ronda 1."""
    return ask_structured(
        llm,
        build_prompt_ronda2(optimizer_output, report, objecion, resultado, refutada),
        ChallengerOutput,
    )
