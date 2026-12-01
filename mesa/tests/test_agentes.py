import json

from mesa import agentes
from mesa.ficha import NOTA
from mesa.informe import InformeMesa, JSON_SCHEMA
from team_agent.config.mercado_disponible import describe_universo


def _todos_los_textos():
    # El bloque de describe_universo() es texto del control, no de la mesa:
    # el Researcher del equipo rígido ya lo ve tal cual (paridad de
    # información, decisión 0126). Se descuenta acá porque lo cubre el
    # propio test del control; este test solo audita lo que la mesa escribió.
    universo = describe_universo()
    textos = [
        ("SYSTEM_LIDER", agentes.SYSTEM_LIDER),
        ("prompt_inicial", agentes.prompt_inicial(3, 23)),
        ("prompt_reanudacion", agentes.prompt_reanudacion(7)),
        # La ficha también entra por el contexto del Investigador y los
        # Escépticos: su NOTA es texto de la mesa y se audita igual.
        ("ficha.NOTA", NOTA),
    ] + [(nombre, a["prompt"] + " " + a["description"]) for nombre, a in agentes.AGENTES.items()]
    for nombre, texto in textos:
        yield nombre, texto.replace(universo, "")


def test_ningun_prompt_nombra_el_tramo_de_evaluacion():
    for nombre, texto in _todos_los_textos():
        for p in agentes.PALABRAS_PROHIBIDAS:
            assert p not in texto.lower(), (nombre, p)


def test_el_esceptico_operativo_tiene_el_coste_a_mano():
    from mesa.agentes import AGENTES, SYSTEM_LIDER

    prompt = AGENTES["esceptico_operativo"]["prompt"]
    assert "coste_ida_y_vuelta_bps" in prompt
    assert "doble de costes" in SYSTEM_LIDER


def test_agentes_json_es_valido_y_declara_herramientas_y_modelo():
    d = json.loads(agentes.agentes_json())
    assert set(d) == {"investigador", "esceptico_estadistico", "esceptico_operativo", "forense"}
    assert d["investigador"]["tools"] == ["mcp__laboratorio__consultar_memoria",
                                          "mcp__laboratorio__ficha_instrumento",
                                          "mcp__laboratorio__fichas_instrumento",
                                          "mcp__laboratorio__consultar_vecindario"]
    for e in ("esceptico_estadistico", "esceptico_operativo"):
        assert "mcp__laboratorio__fichas_instrumento" in d[e]["tools"]
        assert "mcp__laboratorio__consultar_vecindario" in d[e]["tools"]
    vecindario = "mcp__laboratorio__consultar_vecindario"
    assert d["forense"]["tools"] == ["mcp__laboratorio__consultar_vecindario",
                                     "mcp__laboratorio__ficha_instrumento"]
    for a in d.values():
        assert a["model"] == "claude-opus-5" and a["description"] and a["prompt"]
    assert "enviar_al_laboratorio" not in json.dumps([a["tools"] for a in d.values()])


def test_el_investigador_mira_la_celda_antes_de_proponer():
    p = agentes.AGENTES["investigador"]["prompt"]
    assert "mcp__laboratorio__consultar_vecindario" in p
    assert "antes de proponer" in p.split("consultar_vecindario")[1][:200]


def test_el_forense_y_los_escepticos_saben_que_existe_el_vecindario():
    for nombre in ("forense", "esceptico_estadistico", "esceptico_operativo", "investigador"):
        assert "consultar_vecindario" in agentes.AGENTES[nombre]["prompt"]


def test_el_esquema_lleva_todos_los_campos_de_la_idea():
    from team_agent.schemas.strategy import StrategyIdea

    for nombre, texto in (("SYSTEM_LIDER", agentes.SYSTEM_LIDER),
                          ("investigador", agentes.AGENTES["investigador"]["prompt"])):
        for campo in StrategyIdea.model_fields:
            assert f"- {campo}:" in texto, (nombre, campo)
        assert "GRILLA" in texto and "ni escalares" in texto, nombre
        assert "mismo nombre" in texto, nombre


def test_el_esquema_se_genera_desde_el_modelo():
    from team_agent.schemas.strategy import StrategyIdea

    esquema = agentes.esquema_de_la_idea()
    assert esquema.count("\n  - ") == len(StrategyIdea.model_fields)
    assert "- instruments: lista de textos" in esquema
    assert "- param_hints: diccionario" in esquema
    assert "LA HERRAMIENTA mcp__laboratorio__enviar_al_laboratorio" in agentes.SYSTEM_LIDER


def test_el_lider_sabe_las_reglas_del_juego():
    t = agentes.SYSTEM_LIDER
    for frase in ("run_in_background", "una sola revisión", "aprobada", "envios_restantes"):
        assert frase in t


def test_el_investigador_recibe_el_universo_y_la_fecha_limite():
    from team_agent.data.sources import IDEAS_ANTERIORES_A, RESEARCHER_SOURCES
    p = agentes.AGENTES["investigador"]["prompt"]
    assert "INSTRUMENTOS DISPONIBLES" in p and IDEAS_ANTERIORES_A in p
    assert "Fuentes de referencia habituales" in p and RESEARCHER_SOURCES[0] in p


def test_schema_del_informe_es_json_valido_y_revalida():
    s = json.loads(json.dumps(JSON_SCHEMA))
    assert s["type"] == "object" and "envios" in s["properties"]
    ejemplo = {"plan_inicial": "p", "resumen": "r", "envios": [
        {"strategy_id": "S", "hipotesis": "h", "origen": "nueva", "iteracion_de": None,
         "puntaje_estadistico": 7, "puntaje_operativo": 6, "revisada": False, "diagnostico_forense": None}],
        "descartadas_antes_del_laboratorio": [{"hipotesis": "x", "objecion_decisiva": "no llega a 50"}],
        "parada": "presupuesto_agotado"}
    InformeMesa.model_validate(ejemplo)


def test_el_investigador_sabe_que_param_hints_es_la_grilla():
    from mesa.agentes import AGENTES

    prompt = AGENTES["investigador"]["prompt"]
    assert "param_hints" in prompt
    # H5: el prompt escribe "MISMO nombre" en mayúsculas.
    assert "mismo nombre" in prompt.lower()


def test_el_esquema_dice_que_el_laboratorio_puede_ampliar_la_grilla():
    # El Coder cubre la grilla y puede ampliarla (0145); en el humo v2 el
    # Líder leyó "optimiza tal cual" y tomó un óptimo fuera como error (0162).
    esquema = agentes.esquema_de_la_idea()
    assert "tal cual" not in esquema
    assert "ampliarla" in esquema
    assert "fuera" in esquema


def test_el_forense_usa_el_dsr_del_ajuste():
    from mesa.agentes import AGENTES

    prompt = AGENTES["forense"]["prompt"]
    assert "dsr_ajuste ≥ 0,90" in prompt
    assert "dsr_ajuste < 0,80" in prompt


def test_el_lider_no_puede_cerrar_con_envios_sin_gastar():
    # La sesión 2 del experimento cerró con 22 de 23 envíos por "decision_propia"
    # (decisions/0169): una sesión son siempre los envíos del encargo.
    assert "Terminás solo cuando envios_restantes es 0" in agentes.SYSTEM_LIDER
    assert "Nunca cierres con envíos sin gastar" in agentes.SYSTEM_LIDER
    assert "o terminá" not in agentes.SYSTEM_LIDER
    assert "valgan uno" not in agentes.SYSTEM_LIDER


def test_el_encargo_lleva_los_topes_de_la_sesion():
    texto = agentes.prompt_inicial(4, 23)
    for trozo in ("6 lotes", "46 hipótesis", "100 subagentes", "224 turnos"):
        assert trozo in texto
    assert "topes" in agentes.SYSTEM_LIDER


def test_los_escepticos_puntuan_un_lote_por_separado():
    for nombre in ("esceptico_estadistico", "esceptico_operativo"):
        p = agentes.AGENTES[nombre]["prompt"]
        assert "LOTE" in p and "por separado" in p
        assert '"evaluaciones"' in p and "no las comparás" in p
        assert "como mucho 4" in p, "tope de fichas nuevas por encargo"
    # Dos subagentes y dos prompts distintos: no se fusionan (anclaje).
    assert (agentes.AGENTES["esceptico_estadistico"]["prompt"]
            != agentes.AGENTES["esceptico_operativo"]["prompt"])


def test_el_operativo_tiene_la_aritmetica_de_costes():
    p = agentes.AGENTES["esceptico_operativo"]["prompt"]
    for trozo in ("No trates movimiento_medio_por_barra·√H como lo que gana cada operación",
                  "DISPERSIÓN", "ESPERANZA", "σ_barra = movimiento_medio_por_barra / 0,8",
                  "σ_op = σ_barra·√H", "coste_ida_y_vuelta_bps / 10 000", "S* = 1,15",
                  "r = 2c/σ_op", "r ≤ 0,15 pasa", "> 0,30 grave"):
        assert trozo in p, trozo
    # H: movimiento_medio_por_barra es fracción de precio, no bps; costes de un par suman
    # las dos patas y la dispersión sale de la más volátil (se declara cuál).
    assert "fracción del precio" in p
    assert "coste_A + coste_B" in p
    assert "pata más volátil" in p


def test_el_estadistico_consulta_el_vecindario():
    p = agentes.AGENTES["esceptico_estadistico"]["prompt"]
    assert "consultar_vecindario" in p and "4 envíos o más" in p
    # La excusa para no objetar tiene que ser verificable sin el rationale (que el
    # Líder no les pasa): reglas concretas, no "una razón nueva" genérica.
    assert "salvo que sus reglas" in p
    assert "razón nueva y concreta para que esta vez sea distinto" not in p


def test_el_estadistico_no_contradice_al_laboratorio_en_saturadas():
    # Lo que el laboratorio rechaza (celda_saturada) no puede pasar por el
    # Escéptico con la excusa de "reglas distintas": solo una iteración entra.
    p = " ".join(agentes.AGENTES["esceptico_estadistico"]["prompt"].split())
    assert ("si la celda tiene 4 envíos o más y ninguna aprobada, o su familia_en_timeframe "
            "tiene 10 o más y ninguna aprobada, el laboratorio solo la acepta como iteración "
            "de una caída: objeción alta salvo que lo sea.") in p
    assert ("Si el vecindario devuelve disponible=false, objeción alta salvo que sus reglas "
            "(entrada, salida, timeframe, tenencia) difieran de forma concreta de lo que ya "
            "cayó.") in p
    assert "Si su celda lleva 4 envíos o más y ninguna aprobada, objeción de gravedad alta" not in p


def test_el_lider_manda_el_lote_entero_a_los_dos_en_paralelo():
    t = agentes.SYSTEM_LIDER
    assert "lote ENTERO" in t and "en paralelo" in t
    assert "sin el campo rationale" in t


def test_el_formato_del_par_es_legible_para_un_llm():
    # H12: consultar_vecindario toma el par como "a-b" (p. ej. "xauusd-xagusd"), pero
    # nada se lo explicaba a quien tiene que armar esa llamada.
    for nombre in ("esceptico_estadistico", "forense"):
        p = agentes.AGENTES[nombre]["prompt"]
        assert "xauusd-xagusd" in p, nombre
        assert "las dos patas unidas por guion" in p, nombre


def test_el_forense_no_abandona_y_sabe_que_no_tiene_shell():
    p = agentes.AGENTES["forense"]["prompt"]
    assert "abandon" not in p.lower()
    assert "No tenés shell ni archivos" in p
    assert "abandon" not in agentes.SYSTEM_LIDER.lower()


def test_el_forense_tiene_el_protocolo_por_etapa():
    p = agentes.AGENTES["forense"]["prompt"]
    for trozo in ("SÓLIDO", "DÉBIL", "sharpe_ajuste ≥ 1,0", "ancho_meseta ≥ 0,5",
                  "operaciones_ajuste ≥ 100", "sharpe_ajuste < 0,7", "ancho_meseta < 0,3",
                  "operaciones_ajuste < 80", "sharpe_ajuste_costes_x2 ≤ 0", "√H",
                  "parámetro inerte", "4 envíos o más", "sesgo de selección",
                  "nunca se itera una iteración"):
        assert trozo in p, trozo


def test_el_forense_devuelve_el_json_del_protocolo():
    p = agentes.AGENTES["forense"]["prompt"]
    for clave in ('"etapa"', '"causa"', '"ajuste"', '"recomendacion"', '"reformulacion"',
                  '"regla_candidata"', '"pattern"', '"scope"', '"evidencia"',
                  "iterar|cambiar_de_celda"):
        assert clave in p, clave


def test_el_forense_se_organiza_por_motivo_y_cita_los_textos_reales():
    # H7: los motivos de los gates del ajuste ("sin meseta", "evidencia insuficiente
    # en el tramo de ajuste", "doble de costes…", "sesgo de selección") llegan con
    # decision "vetada", no como caída en el optimizador; y el texto real del
    # optimizador es "ninguna de las N configuraciones … resultó rentable".
    p = agentes.AGENTES["forense"]["prompt"]
    for motivo in ("resultó rentable", "entorno frágil", "está mal especificado",
                   "no opera lo suficiente", "sin meseta",
                   "evidencia insuficiente en el tramo de ajuste",
                   "el edge no sobrevive al doble de costes en el tramo de ajuste",
                   "el Sharpe no sobrevive al sesgo de selección",
                   "descartada en la evaluación"):
        assert motivo in p, motivo
    assert "ninguna configuración rentable" not in p
    grupo_del_ajuste = p[p.index("2) "):p.index("3) ")]
    assert "vetada" in grupo_del_ajuste and "sin meseta" in grupo_del_ajuste
    grupo_oculto = p[p.index("3) "):]
    assert "descartada en la evaluación" in grupo_oculto
    assert grupo_oculto.index("descartada en la evaluación") < grupo_oculto.index("SÓLIDO")


def test_el_sesgo_de_seleccion_manda_sobre_un_motivo_combinado():
    # validation.py encadena evidencia → costes → sin meseta → sesgo de selección:
    # "sin meseta: …; el Sharpe no sobrevive al sesgo de selección: …" no puede
    # caer en Grilla (iterable) por ir primero.
    p = agentes.AGENTES["forense"]["prompt"]
    assert ("si algún fragmento es del sesgo de selección, manda Sesgo de\n"
            "selección aunque venga después de otro") in p
    assert "el motivo del\n       sesgo de selección que no se pudo calcular" in p
    grupo = p[p.index("2) "):p.index("3) ")]
    assert grupo.index("Sesgo de selección") < grupo.index("Grilla")
    sesgo = grupo[grupo.index("· Sesgo de selección"):grupo.index("· Pocas operaciones")]
    assert "cambiar_de_celda y una regla" in sesgo


def test_ninguna_rentable_es_de_la_tesis_salvo_costes_que_la_expliquen():
    # decisions/0042: "opera y no gana" es falta de edge, no de costes.
    p = agentes.AGENTES["forense"]["prompt"]
    grupo = p[p.index("2) "):p.index("3) ")]
    sin_edge = grupo[grupo.index("· Sin edge"):grupo.index("· Costes")]
    assert "resultó rentable" in sin_edge
    assert "Es de la tesis: cambiar_de_celda y una" in sin_edge
    assert "r = 2c/σ_op > 0,30" in sin_edge
    costes = grupo[grupo.index("· Costes"):grupo.index("· Grilla")]
    assert "resultó rentable" not in costes
    for motivo in ("no se pudo sondear ningún vecino", "el stop declarado (…) no se disparó",
                   "Otro motivo del ajuste"):
        assert motivo in grupo, motivo


def test_el_lider_solo_llama_al_forense_con_caidas_de_la_idea():
    t = agentes.SYSTEM_LIDER
    paso = t[t.index("5. Con cada caída"):t.index("6. NUNCA")]
    for d in ("caida_en_coder", "caida_en_optimizador", "vetada", "nunca error",
              "idea_invalida", "celda_saturada"):
        assert d in paso, d


def test_el_lider_sabe_que_el_forense_diagnostica():
    t = agentes.SYSTEM_LIDER
    assert "el forense diagnostica" in t
    assert "nunca se itera una iteración" in t and "iteracion_de" in t
    assert "reglas candidatas" in t


def test_el_lider_fija_las_celdas_antes_de_pedir_un_lote():
    t = agentes.SYSTEM_LIDER
    assert "plan de reparto" in t and "celda_saturada" in t


def test_el_encargo_con_plan_sigue_limpio():
    from mesa.reparto import clasificar, cuotas, texto_para_el_lider
    from team_agent.agents.terreno import Celda, MapaTerreno
    mapa = MapaTerreno("claude-mesa", 3, (Celda("pares", "2h", "par:fx/fx", 31, 0, 5, 10, 16),))
    texto = agentes.prompt_inicial(4, 23, texto_para_el_lider(mapa, cuotas(23), clasificar(mapa)))
    for p in agentes.PALABRAS_PROHIBIDAS:
        assert p not in texto.lower()


def test_el_informe_v2_es_compatible_con_el_del_humo():
    viejo = {"plan_inicial": "p", "resumen": "r", "envios": [
        {"strategy_id": "S", "hipotesis": "h", "origen": "iteracion", "iteracion_de": "S0",
         "puntaje_estadistico": 7, "puntaje_operativo": 6, "revisada": False,
         "diagnostico_forense": "pocas operaciones"}],
        "descartadas_antes_del_laboratorio": [{"hipotesis": "x", "objecion_decisiva": "no llega a 50"}],
        "parada": "presupuesto_agotado"}
    i = InformeMesa.model_validate(viejo)
    assert i.reglas_candidatas == [] and i.reparto_declarado == {}
    assert i.envios[0].forense is None and i.envios[0].diagnostico_forense == "pocas operaciones"
    assert i.envios[0].celda is None
    assert i.descartadas_antes_del_laboratorio[0].eje == "otro"
    assert i.descartadas_antes_del_laboratorio[0].descartada_por == "lider"


def test_una_regla_candidata_se_recorta_a_300_caracteres():
    # Un maxLength en el esquema del CLI invalidaría el informe entero por una
    # sola regla de 301 caracteres: se recorta al validar.
    from mesa.informe import ReglaCandidata
    assert len(ReglaCandidata(pattern="x" * 400).pattern) == 300
    assert ReglaCandidata(pattern="corta").pattern == "corta"
    informe = InformeMesa.model_validate_json(json.dumps({
        "plan_inicial": "p", "resumen": "r", "envios": [], "descartadas_antes_del_laboratorio": [],
        "parada": "sin_hipotesis", "reglas_candidatas": [{"pattern": "y" * 400}]}))
    assert informe.reglas_candidatas[0].pattern == "y" * 300


def test_el_esquema_no_limita_el_largo_de_la_regla():
    regla = JSON_SCHEMA["$defs"]["ReglaCandidata"]["properties"]["pattern"]
    assert "maxLength" not in regla


def test_el_lider_sabe_donde_van_las_reglas_y_los_ejes():
    t = agentes.SYSTEM_LIDER
    assert "en reglas_candidatas" in t
    assert "campo forense del envío" in t
    assert "cada una con su eje" in t and "descartada_por (lider" in t
    assert "strategy_id que el laboratorio te devolvió, con su celda" in t


def test_el_lider_marca_las_iteraciones_ante_los_escepticos():
    # Sin esto el Escéptico estadístico no puede saber si una hipótesis en una
    # celda saturada es la iteración que el laboratorio aceptaría.
    t = " ".join(agentes.SYSTEM_LIDER.split())
    assert "Si una hipótesis es la iteración de un envío caído, lo decís junto a ella" in t
