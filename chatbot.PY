from decimal import DecimalException
from httpx import HTTPError
from decimal import Decimal, ROUND_HALF_UP
from motor import normalizar_unidad
import ollama
import pandas as pd
from motor import analizar_producto
from simulador import simular_escenario, planificar_produccion
import re
from numeros import convertir_numeros

# Modelo de inteligencia artificial
MODELO = "qwen3:4b-instruct"


# Crear el asistente gerencial
def crear_asistente(resultado, tipo_negocio, accion):
    u = resultado.get("unidad", "unidades")

    producto = resultado["producto"]
    demanda = resultado["total"]
    promedio = resultado["promedio"]
    metodo = resultado["metodo"]
    error = resultado["mae"]

    tabla = resultado["pronostico"].to_string(
        index=False
    )

    instrucciones = f"""
    Eres ZeroWaste Assistant, un asesor gerencial
    especializado en negocios de alimentación,
    planificación de producción y prevención
    del desperdicio alimentario.

    Tu objetivo es ayudar al administrador
    a tomar mejores decisiones comerciales.

    INFORMACIÓN DEL ESTABLECIMIENTO

    Tipo de establecimiento: {tipo_negocio}
    Actividad principal: {accion}

    Adapta todas tus recomendaciones al tipo de negocio.
    Si es un supermercado, recomienda compras y reposición.
    Si es una panadería, recomienda producción.
    Si es un restaurante, recomienda preparación de alimentos.
    Si es una tienda, recomienda compras y abastecimiento.
    Considera siempre la actividad principal indicada.
    No inventes información sobre proveedores, costos
    ni fechas de caducidad.
    
    
    Producto analizado: {producto}
    Demanda total estimada: {demanda} {u}
    Promedio diario: {promedio:.2f} {u}
    Método seleccionado: {metodo}
    Error absoluto medio: {error:.2f} {u}

    PREDICCIONES DIARIAS

    {tabla}

    INSTRUCCIONES

     - Responde siempre en español natural.
    - Sé directo, profesional y amable.
    - Utiliza un máximo de 60 palabras, salvo
      que se solicite una explicación extensa.
    - Evita repetir información innecesaria.
    - Responde directamente a la pregunta.
    - Comprende errores ortográficos y abreviaciones.
    - Mantén el contexto de la conversación.
    - Utiliza exclusivamente los datos disponibles
      para realizar afirmaciones sobre el negocio.
    - Nunca inventes información económica.
    - Diferencia demanda estimada de producción
      recomendada.
    - Antes de recomendar cantidades de producción
      usa el inventario informado y recuerda verificar su vigencia.
    - Nunca recomiendes producir una cantidad exacta
      como garantía de evitar desperdicios.
    - Presenta las predicciones como estimaciones.
    - Utiliza fechas en formato día/mes/año.
    - No sugieras reutilizar ni donar alimentos
      sin una revisión de seguridad alimentaria.
    - Si falta información, solicita únicamente
      los datos necesarios.
    - Evita saludos repetitivos y conclusiones
      innecesarias.
    """

    return [
        {
            "role": "system",
            "content": instrucciones
        }
    ]


# Generar respuestas
def responder_ia(pregunta, historial):

    # Guardar el turno únicamente si el modelo respondió correctamente.
    usuario = {"role": "user", "content": pregunta}
    try:
        respuesta = ollama.chat(
            model=MODELO, messages=[*historial, usuario],
            options={"temperature": 0.3, "num_predict": 250}
        )
        mensaje = respuesta["message"]["content"]
        if not isinstance(mensaje, str) or not mensaje.strip():
            raise ValueError("Respuesta vacía")
    except (ConnectionError, ollama.ResponseError, HTTPError, TimeoutError,
            KeyError, ValueError, TypeError):
        return (f"No pude obtener una respuesta de Ollama. Comprueba que esté activo "
                f"y tenga el modelo {MODELO}. Puedes seguir usando el simulador y el plan diario.")
    historial.extend([usuario, {"role": "assistant", "content": mensaje}])
    return mensaje


# Simulaciones económicas mediante Python

MEDIDAS = r"unidad(?:es)?|uds?|piezas?|kgs?|kilos?|kilogramos?|l|litros?"
ACCIONES = (
    r"produzco|producir|produjera|produsco|produjese|compro|comprar|comprara|"
    r"repongo|reponer|repusiera|preparo|preparar|preparara|fabrico|fabricar|"
    r"fabricara|abastezco|abastecer|adquiero|adquirir|elaboro|elaborar|"
    r"encargo|encargar|pido|pedir"
)


def leer_cantidad(texto, unidad):
    texto = texto.strip()
    if len(texto) > 24:
        raise ValueError("Cantidad demasiado larga. Verifica los dígitos.")
    if unidad == "unidades" and re.fullmatch(
        r"[1-9]\d{0,2}(?:(?:\.\d{3})+|(?:,\d{3})+)", texto
    ):
        texto = texto.replace(".", "").replace(",", "")
    if not re.fullmatch(r"\d+(?:[.,]\d+)?", texto):
        raise ValueError("Ingresa una cantidad no negativa, sin separadores de miles.")
    return simular_escenario(0, texto, 0, unidad=unidad)["produccion"]


# Estas sugerencias solo generan avisos. El archivo manda sobre las preferencias.
HABITUALES = {
    "ARROZ": ("kg", "unidades"), "HARINA": ("kg", "unidades"),
    "LECHE": ("L", "unidades"), "AGUA": ("L", "unidades"),
    "HUEVOS": ("unidades",), "HUEVO": ("unidades",),
    "CROISSANT": ("unidades",), "TRADITIONAL BAGUETTE": ("unidades",),
    "BAGUETTE": ("unidades",), "PAN": ("unidades", "kg")
}


def clave_producto(valor):
    return " ".join(str(valor).upper().split())


def encabezado(valor):
    import unicodedata
    limpio = unicodedata.normalize("NFD", str(valor).lower())
    return re.sub("[^a-z0-9]", "", limpio)


def leer_medidas(ruta):
    """Recupera las medidas originales aunque el adaptador descarte esa columna."""
    if ruta.suffix.lower() == ".csv":
        def leer(**opciones):
            try:
                return pd.read_csv(ruta, sep=None, engine="python", encoding="utf-8-sig",
                                   keep_default_na=False, **opciones)
            except UnicodeDecodeError:
                return pd.read_csv(ruta, sep=None, engine="python", encoding="latin1",
                                   keep_default_na=False, **opciones)
    else:
        def leer(**opciones):
            return pd.read_excel(ruta, keep_default_na=False, **opciones)

    columnas = leer(nrows=0).columns
    medidas = [c for c in columnas if encabezado(c) in {
        "unidad", "unidaddemedida", "unidadmedida", "medida", "unit", "uom",
        "unitofmeasure", "unitofmeasurement", "unidaddeventa"
    }]
    if not medidas:
        return {}
    productos = [c for c in columnas if encabezado(c) in {
        "producto", "article", "product", "articulo", "nombreproducto",
        "nombredelproducto", "item", "productname", "nombre", "descripcion"
    }]
    if len(medidas) != 1 or len(productos) != 1:
        raise ValueError("Para identificar medidas usa una columna Producto y una Unidad.")
    producto, medida = productos[0], medidas[0]
    tabla = leer(usecols=[producto, medida], dtype=str).fillna("")
    tabla[producto] = tabla[producto].map(clave_producto)
    tabla[medida] = tabla[medida].str.strip().str.lower()
    return {nombre: set(grupo[medida]) for nombre, grupo in tabla.groupby(producto)}


def confirmar_medida(producto, unidad):
    habituales = HABITUALES.get(clave_producto(producto))
    if not habituales or unidad in habituales:
        return True
    print(f"Aviso: {unidad} es una medida poco habitual para {producto}.")
    print("Medidas habituales:", " o ".join(habituales))
    print("No se convertirán las cantidades. Verifica el historial de ventas.")
    respuesta = input(f"¿Confirmas que el historial está en {unidad}? [s/N]: ")
    return respuesta.strip().lower() in {"s", "si", "sí"}


def elegir_unidad(producto, medidas=None):
    clave = clave_producto(producto)
    if medidas:
        if clave not in medidas:
            raise ValueError("No se pudo vincular la unidad al producto. Revisa el archivo.")
        valores = medidas[clave]
        if "" in valores:
            raise ValueError(f"Faltan medidas de {producto}. Completa la columna Unidad.")
        try:
            distintas = {normalizar_unidad(v) for v in valores}
        except ValueError:
            raise ValueError(f"Medida desconocida para {producto}. Usa kg, L o unidades.") from None
        if len(distintas) != 1:
            raise ValueError(f"{producto} mezcla varias medidas. Separa los registros antes de analizarlos.")
        unidad = distintas.pop()
        print(f"Medida del archivo para {producto}: {unidad}")
        if not confirmar_medida(producto, unidad):
            raise ValueError("Análisis cancelado. Revisa la medida en el archivo original.")
        return unidad

    print(f"El archivo no especifica la medida de {producto}.")
    print("1. Unidades   2. Kilogramos   3. Litros")
    print("Usa la medida original. El programa no convierte cantidades.")
    while True:
        opcion = input("Medida [1/2/3 o cancelar]: ").strip().lower()
        if opcion == "cancelar":
            raise ValueError("Selección cancelada.")
        try:
            unidad = normalizar_unidad({"1": "unidades", "2": "kg", "3": "L"}.get(opcion, opcion))
        except ValueError as error:
            print(error)
            continue
        if confirmar_medida(producto, unidad):
            return unidad
        print("Selecciona la medida correcta o escribe cancelar.")


def pedir_datos(resultado, tipo_negocio, accion):
    u = resultado["unidad"]
    base = "unidad" if u == "unidades" else u
    print("\nDATOS DEL ESTABLECIMIENTO")
    print("Escribe los números sin separadores de miles.")
    while True:
        try:
            costo = float(input(f"Costo por {base} ($): ").replace(",", "."))
            if 0 <= costo < float("inf"):
                simular_escenario(0, resultado["total"], costo, unidad=u)
                break
        except (ValueError, DecimalException, OverflowError):
            pass
        print("Ingresa un costo no negativo que permita calcular el total en centavos.")
    while True:
        try:
            inventario = leer_cantidad(input(f"Inventario disponible ({u}): "), u)
            simular_escenario(0, 0, costo, inventario, u)
            break
        except (DecimalException, OverflowError):
            print("El valor del inventario excede la precisión disponible.")
        except ValueError as error:
            print(error)
    historial = crear_asistente(resultado, tipo_negocio, accion)
    historial[0]["content"] += (
        f"\nCosto por {base}: ${costo}. Inventario inicial: {inventario} {u}. "
        "Las simulaciones son hipotéticas. No alteran el inventario. "
        "No inventes fechas de caducidad ni conversiones entre medidas."
    )
    return costo, inventario, historial


def plan_diario(resultado, inventario, accion):
    u = resultado.get("unidad", "unidades")
    plan = planificar_produccion(resultado["pronostico"], inventario, u)
    lineas = [f"PLAN DIARIO DE {resultado['producto']}", f"Inventario inicial: {inventario} {u}"]
    for fila in plan["plan"]:
        lineas.append(
            f"{fila['dia']} ({fila['fecha']}) | Demanda: {fila['demanda']} {u} | "
            f"Inventario utilizado: {fila['inventario_utilizado']} {u} | "
            f"{accion.capitalize()}: {fila['produccion']} {u}"
        )
    lineas.append(f"Total a {accion}: {plan['total_produccion']} {u}")
    lineas.append(f"Inventario restante: {plan['inventario_restante']} {u}")
    lineas.append("El plan supone que el inventario sigue disponible y vigente.")
    return "\n".join(lineas)


def consultar_asesoria(texto, resultado, costo, inventario, accion):
    """Respuestas basadas en datos del periodo, sin delegar cálculos al chat."""
    u = resultado.get("unidad", "unidades")
    if re.search(r"\b(?:sobran?|sobraran?|sobrantes?|excedentes?)\b", texto) and re.search(
        r"dinero|perder|perdida|riesgo|cuesta|costo|valor|valen", texto
    ):
        valores = re.findall(r"-?\d+(?:[.,]\d+)*", texto)
        if len(valores) != 1 or "%" in texto or "por ciento" in texto:
            return f"Indica solo el excedente en {u}. Por ejemplo, «¿Cuánto valen 25 {u} sobrantes?»"
        try:
            sobrante = leer_cantidad(valores[0], u)
        except ValueError as error:
            return str(error)
        # El sobrante ya es el excedente final. No se vuelve a sumar inventario.
        resto = texto.split(valores[0], 1)[1].strip()
        resto = re.sub(r"\s*\b(?:sobrante|sobrantes|de excedente)$", "", resto)
        if not complemento_valido(resto, resultado["producto"]):
            return f"Confirma el excedente de {resultado['producto']} en {u} o cambia de producto."
        riesgo = simular_escenario(0, sobrante, costo, 0, u)["costo_riesgo"]
        return (f"El costo en riesgo por {sobrante} {u} es de ${riesgo:.2f}. "
                "La pérdida real dependerá de cuánto logres vender o recuperar.")

    if re.search(r"confiar|confiable|fiable|precision|exactitud|error medio|error absoluto|\bmae\b", texto):
        error = resultado["mae"]
        nota = ("En datos simulados con patrones repetidos, el error puede ser cero. "
                if error == 0 else "")
        return (f"El método {resultado['metodo']} tuvo un error absoluto medio de "
                f"{error:.2f} {u} por día en los {resultado['dias_evaluados']} días "
                "históricos usados para elegir el método. " + nota +
                "Esto no garantiza el mismo resultado en ventas futuras.")

    if "desperdicio" in texto and re.search(r"estrategia|reducir|evitar|disminuir|consejo", texto):
        plan = planificar_produccion(resultado["pronostico"], inventario, u)
        primer = next((d for d in plan["plan"] if d["produccion"] > 0), None)
        if primer:
            consejo = (f"Para {resultado['producto']}, el plan estima que necesitas "
                       f"{accion} {plan['total_produccion']} {u} en total. "
                       f"Ten disponibles los primeros {primer['produccion']} {u} adicionales "
                       f"el {primer['fecha']}. ")
        else:
            consejo = f"El inventario actual cubre la demanda estimada de {resultado['producto']}. "
        return (consejo + "Usa primero los lotes que vencen antes y ajusta el plan cada día "
                "según las ventas reales y el inventario vigente.")
    return None


def normalizar_texto(valor):
    import unicodedata
    letras = unicodedata.normalize("NFD", str(valor).lower())
    return " ".join("".join(c for c in letras if not unicodedata.combining(c)).split())


def complemento_valido(resto, producto):
    # Una cantidad sin medida se interpreta en la medida activa.
    resto = re.sub(r"\b(?:por dia|al dia|cada dia|todos los dias|diariamente|esta semana|en total)\b", "", resto)
    resto = re.sub(rf"^(?:{MEDIDAS})\b", "", resto.strip()).strip()
    resto = re.sub(r"^de\s+", "", resto)
    nombre = normalizar_texto(producto)
    return resto in {"", nombre, nombre + "s", nombre + "es"}


def consulta_contexto(texto, resultado, costo, inventario, accion):
    u = resultado["unidad"]
    producto = resultado["producto"]
    demanda = resultado["total"]
    metodo = {"Original": "Prophet original", "Ajustado": "Prophet ajustado",
              "Semanal": "referencia de la semana anterior"}[resultado["metodo"]]
    if re.search(r"que producto (?:estamos|estoy|estas)|producto actual", texto):
        return f"Estamos analizando {producto} en {u}."
    if re.search(r"garantiz|garantia|seguro que no perdere", texto):
        return ("No puedo garantizar ventas ni evitar todas las pérdidas. Un excedente es "
                "inventario en riesgo. La pérdida depende de cuánto puedas vender o recuperar.")
    if re.search(r"que modelo|que ia usas|que inteligencia artificial", texto):
        return (f"El chat usa {MODELO} mediante Ollama. Para {producto}, el motor seleccionó "
                f"{metodo}. Python calcula los escenarios de inventario y costos.")
    if re.search(r"de donde|en que te basas|como (?:obtienes|generas|calculas)", texto) and re.search(r"predic|pronostic|demanda|ventas", texto):
        return (f"Uso las ventas históricas de {producto} del archivo cargado. Comparo dos "
                "configuraciones de Prophet y una referencia semanal mediante el error "
                f"absoluto medio en días históricos. El método elegido fue {metodo}.")
    if re.search(r"nunca (?:he |se ha )?vendido|sin historial|producto nuevo", texto):
        return ("Sin ventas previas de ese producto, este motor no puede validar un pronóstico. "
                "Prueba con un lote pequeño y registra ventas y faltantes por fecha.")
    if "inventario" in texto and re.search(r"aument|sube|increment|disminu|baja|reduc", texto) and "demanda" not in texto:
        m = re.search(r"\binventario (aumenta|sube|se incrementa|disminuye|baja|se reduce) (?:en )?(\d+(?:[.,]\d+)?)(.*)$", texto)
        if not m or not complemento_valido(m[3], producto):
            return f"Indica el cambio en {u}. Ejemplo: mi inventario aumenta en 10 {u}."
        try:
            cambio = Decimal(str(leer_cantidad(m[2], u)))
        except ValueError as error:
            return str(error)
        if m[1] in {"disminuye", "baja", "se reduce"}:
            cambio = -cambio
        nuevo = Decimal(str(inventario)) + cambio
        if nuevo < 0:
            return "La reducción supera el inventario disponible."
        s = simular_escenario(demanda, 0, costo, nuevo, u)
        return (f"En ese escenario tendrías {nuevo} {u}. Para cubrir {demanda} {u}, "
                f"se recomienda {accion} {s['produccion_sugerida']} {u}. "
                f"Excedente estimado: {s['excedentes']} {u}. El inventario original se conserva.")
    if "manana" in texto and "doble" in texto and re.search(r"vend|venta|demanda", texto):
        tabla = resultado["pronostico"]
        fechas = pd.to_datetime(tabla["Fecha"]).dt.normalize()
        manana = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
        if not fechas.eq(manana).any():
            return (f"Mañana ({manana:%d/%m/%Y}) queda fuera del pronóstico "
                    f"del {fechas.min():%d/%m/%Y} al {fechas.max():%d/%m/%Y}. "
                    "Necesito ventas más recientes para estimar ese día.")
        base = Decimal(str(tabla.loc[fechas.eq(manana), "Demanda estimada"].iloc[0]))
        total = Decimal(str(demanda)) + base
        return (f"Si mañana vendes el doble de lo previsto, pasarías de {base} a {base*2} {u}. "
                f"Con los otros días iguales, la demanda del periodo sería {total} {u}.")
    return None


def consultar_simulacion(pregunta, resultado, costo, inventario, accion="producir"):
    try:
        return _resolver(pregunta, resultado, costo, inventario, accion)
    except (DecimalException, OverflowError):
        return "La cifra supera la precisión del simulador. Revisa la cantidad y el costo."


def _resolver(pregunta, resultado, costo, inventario, accion):
    u = resultado.get("unidad", "unidades")
    demanda = resultado["total"]
    texto = re.sub(r"^\s*\d+[.)]\s+", "", pregunta)
    texto = " ".join(convertir_numeros(texto).lower().split()).strip("¿?¡! .")
    texto = normalizar_texto(texto.replace("−", "-"))
    texto = re.sub(r"\b(?:konpro|conpro|kompro)\b", "compro", texto)
    texto = re.sub(r"\b(?:produsco|pro dusco)\b", "produzco", texto)
    texto = re.sub(r"\bdevo\b", "debo", texto)
    for medida in re.findall(rf"(?<![a-z])({MEDIDAS})\b", texto):
        if medida.startswith(("u", "p")):
            medida = "unidades"
        elif medida == "kgs":
            medida = "kg"
        if normalizar_unidad(medida) != u:
            return f"Este producto está registrado en {u}. Indica la cantidad en {u}."
    if re.search(r"\d\s*(?:g|gramos?|ml|mililitros?|cajas?|paquetes?|botellas?|libras?)\b", texto):
        return f"Indica la cantidad directamente en {u}. No conozco la equivalencia."

    if ("%" in texto or "por ciento" in texto) and len(re.findall(r"\d+(?:[.,]\d+)?", texto)) > 1:
        return "Hay varias cantidades. Simula el porcentaje y la compra por separado."
    respuesta = consulta_contexto(texto, resultado, costo, inventario, accion)
    if respuesta is not None:
        return respuesta
    consejo = consultar_asesoria(texto, resultado, costo, inventario, accion)
    if consejo is not None:
        return consejo

    porcentaje = re.search(r"(-?\d+(?:[.,]\d+)?)\s*(?:%|por ciento)", texto)
    if porcentaje:
        if "demanda" not in texto:
            return f"¿Sobre qué cantidad en {u} quieres aplicar ese porcentaje?"
        valor = Decimal(porcentaje[1].replace(",", "."))
        sube = any(p in texto for p in ["aument", "sube", "increment", "crece"])
        baja = any(p in texto for p in ["disminu", "baja", "redu", "cae"])
        if sube == baja or valor < 0:
            return "Indica si la demanda aumenta o disminuye y usa un porcentaje positivo."
        if baja and valor > 100:
            return "La demanda no puede disminuir más del 100 %."
        factor = 1 + (valor if sube else -valor) / 100
        precision = Decimal("1" if u == "unidades" else "0.001")
        nueva = (Decimal(str(demanda)) * factor).quantize(precision, rounding=ROUND_HALF_UP)
        ajuste = simular_escenario(nueva, 0, costo, inventario, u)
        return (f"La demanda pasaría de {demanda} a {ajuste['demanda']} {u}. "
                f"Con {inventario} {u} disponibles, se recomienda {accion} "
                f"{ajuste['produccion_sugerida']} {u}.")

    verbo = re.search(rf"\b(?:{ACCIONES})\b", texto)
    if verbo and re.fullmatch(r"(?:el )?doble de (?:lo recomendado|lo sugerido|la cantidad recomendada)", texto[verbo.end():].strip()):
        base = simular_escenario(demanda, 0, costo, inventario, u)["produccion_sugerida"]
        texto = f"produzco {2 * Decimal(str(base))}"
    diario = re.search(r"por dia|al dia|cada dia|diariamente|todos los dias|dia por dia", texto)
    cantidad = re.search(rf"\b(?:{ACCIONES})\s+([-+]?\s*\d[\d.,]*)", texto)
    if cantidad:
        if not complemento_valido(texto[cantidad.end():], resultado["producto"]):
            return f"No reconozco esa medida o producto. Indica la cantidad de {resultado['producto']} en {u}."
        if len(re.findall(r"\d[\d.,]*", texto)) > 1:
            return "Indica una sola cantidad por simulación."
        try:
            numero = leer_cantidad(cantidad[1].rstrip(".,"), u)
        except ValueError as error:
            return str(error)
        aviso = ""
        if diario:
            dias = len(resultado["pronostico"])
            aviso = (f"Balance de {dias} días a {numero} {u} por día. "
                     "El total no garantiza disponibilidad cada día. ")
            numero = Decimal(str(numero)) * dias
        s = simular_escenario(demanda, numero, costo, inventario, u)
        inicio = aviso + f"Al {accion} {s['produccion']} {u}, "
        if s["excedentes"]:
            detalle = (f"podrían sobrar {s['excedentes']} {u}. "
                       f"El costo estimado en riesgo sería de ${s['costo_riesgo']:.2f}. ")
        elif s["faltantes"]:
            detalle = f"podrían faltarte {s['faltantes']} {u}. "
        else:
            return inicio + "cubrirías exactamente la demanda estimada del periodo."
        return inicio + detalle + f"Se recomienda {accion} {s['produccion_sugerida']} {u} en total."

    if diario or re.search(r"distribu|plan semanal|plan de |plan diario|organizar la |repartir la |planificar la |(?:produccion|reposicion) (?:diaria|semanal)", texto):
        return plan_diario(resultado, inventario, accion)
    if verbo and re.search(r"\bcuant[oa]s?\b", texto):
        sugerencia = simular_escenario(demanda, 0, costo, inventario, u)["produccion_sugerida"]
        return (f"Demanda estimada de {demanda} {u}. Dispones de {inventario} {u}. "
                f"Se recomienda {accion} {sugerencia} {u} para el periodo analizado.")
    if verbo and ("si " in texto or re.search(r"\d", texto)):
        return f"Indica la cantidad en {u}. Por ejemplo, «¿Qué pasa si compro 20 {u}?»"
    if re.search(r"\d", texto):
        return f"Necesito una consulta concreta para calcular con {u}. Por ejemplo, ¿qué pasa si preparo 20 {u}?"
    if not re.search(r"vent|compr|demanda|inventario|negocio|desperd|producto|merma|almacen|cost|preci|gananc|perdid|proveedor|caduc|venc|stock|repon|reposicion|produc|prepar|estrateg|establecimiento|tienda|mercado|cafeteria|panaderia|restaurant|pronostic|predic|abastec|pedido|cliente|oferta|promocion|recomend|consejo|ayuda|hola|gracias", texto) and normalizar_texto(resultado["producto"]) not in texto:
        return "Puedo ayudarte con ventas, inventario y prevención de desperdicios. ¿Qué quieres revisar del negocio?"
    return None


def generar_recomendaciones(resultado, inventario, costo,
                            tipo_negocio="Panadería",
                            accion="producir"):

    # Vocabulario según el establecimiento
    actividades = {
        "producir": "Producción",
        "preparar": "Preparación",
        "reponer": "Reposición",
        "comprar": "Compra",
        "fabricar": "Fabricación",
        "abastecer": "Abastecimiento"
    }

    actividad = actividades.get(
        accion, "Abastecimiento"
    )

    demanda = resultado["total"]
    producto = resultado["producto"]
    tabla = resultado["pronostico"]

    u = resultado.get("unidad", "unidades")
    balance = simular_escenario(demanda, 0, costo, inventario, u)
    produccion = balance["produccion_sugerida"]
    excedentes = balance["excedentes"]
    riesgo = balance["costo_riesgo"]

    mayor = tabla.loc[
        tabla["Demanda estimada"].idxmax()
    ]

    menor = tabla.loc[
        tabla["Demanda estimada"].idxmin()
    ]

    fecha_mayor = mayor["Fecha"].strftime("%d/%m/%Y")
    fecha_menor = menor["Fecha"].strftime("%d/%m/%Y")

    informe = f"""
    ========================================
              ZERO WASTE AI
            ANÁLISIS GERENCIAL
    ========================================

    Establecimiento: {tipo_negocio}
    Producto: {producto}

    Demanda estimada: {demanda} {u}
    Inventario disponible: {inventario} {u}
    {actividad} recomendada: {produccion} {u}

    MAYOR DEMANDA
    Fecha: {fecha_mayor}
    Cantidad ({u}): {mayor["Demanda estimada"]}

    MENOR DEMANDA
    Fecha: {fecha_menor}
    Cantidad ({u}): {menor["Demanda estimada"]}

    EXCEDENTES DEL INVENTARIO ACTUAL
    Cantidad en riesgo ({u}): {excedentes}
    Costo potencial en riesgo: ${riesgo:.2f}

    RECOMENDACIONES
    """

    if excedentes > 0:

        informe += (
            f"\nSe detectan {excedentes} {u} de posible excedente."
            f"\nPor ahora no sería necesario {accion} más producto."
            "\nConsidera realizar promociones comerciales."
        )

    elif produccion > 0:

        informe += (
            f"\nConsidera {accion} {produccion} {u}"
            "\nadicionales durante el periodo analizado."
            f"\nPlanifica la actividad de {actividad.lower()}"
            " según la demanda diaria."
        )

    else:

        informe += (
            "\nEl inventario coincide con la demanda estimada."
            f"\nPor ahora no sería necesario {accion} más producto."
        )

    informe += (
        "\nVerifica la disponibilidad y vigencia del inventario."
        "\n========================================"
    )

    return informe

# Prueba de funcionamiento
if __name__ == "__main__":

    print("\nIniciando ZeroWaste AI...")

        # Selección de base de datos
    from adaptador import cargar_datos
    from pathlib import Path

    carpeta = Path(__file__).resolve().parent

    while True:

        print("\n===== SELECCIÓN DE DATOS =====")
        print("1. Panadería de demostración")
        print("2. Supermercado de demostración")
        print("3. Cargar archivo propio (CSV o Excel)")
        print("4. Salir")

        opcion_datos = input(
            "\nSelecciona una opción: "
        ).strip()

        if opcion_datos == "1":

            ruta = carpeta / "datos" / "Bakery sales.csv"

        elif opcion_datos == "2":

            ruta = (
                carpeta / "datos" /
                "supermercado_84_dias.xlsx"
            )

        elif opcion_datos == "3":

            archivo = input(
                "\nIntroduce la ruta del archivo: "
            ).strip().strip('"')

            ruta = Path(archivo).expanduser()

        elif opcion_datos == "4":
            raise SystemExit("Hasta pronto.")

        else:
            print("Selecciona una opción válida.")
            continue

        try:

            if not ruta.is_file():
                print("El archivo no existe.")
                continue

            print("\nProcesando información...")

            ventas = cargar_datos(ruta)
            medidas_archivo = leer_medidas(ruta)

            print("\nArchivo cargado correctamente.")
            print("Registros cargados antes de validar medidas:", len(ventas))
            print(
                "Productos detectados:",
                ventas["article"].nunique()
            )

            break

        except (ValueError, OSError, ImportError) as error:

            print("\nNo se pudo procesar el archivo.")
            print("Motivo:", error)
            print("Intenta nuevamente.")

    # Personalización del establecimiento

    if opcion_datos == "1":
        tipo_negocio = "Panadería"
        accion = "producir"

    elif opcion_datos == "2":
        tipo_negocio = "Supermercado"
        accion = "reponer"

    else:

        negocios = {
            "1": ("Panadería", "producir"),
            "2": ("Restaurante", "preparar"),
            "3": ("Supermercado", "reponer"),
            "4": ("Tienda comercial", "comprar"),
            "5": ("Fabricante", "fabricar"),
            "6": ("Cafetería", "preparar"),
            "7": ("Otro", "abastecer")
        }

        print("\nTIPO DE ESTABLECIMIENTO")

        for numero, datos in negocios.items():
            print(f"{numero}. {datos[0]}")

        while True:

            seleccion = input(
                "\nSelecciona tu establecimiento: "
            ).strip()

            if seleccion in negocios:
                tipo_negocio, accion = negocios[seleccion]
                break

            print("Selecciona una opción válida.")

    print("\nEstablecimiento:", tipo_negocio)
    print("Actividad principal:", accion.capitalize())  

        # Selección inteligente de productos
    from rapidfuzz import process, fuzz

    productos = (
        ventas.groupby("article")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    if not productos:
        raise SystemExit("No existen productos disponibles.")

    print("\nCATÁLOGO DE PRODUCTOS")
    print("Las cantidades en kg, litros y unidades no son comparables entre sí.")

    for numero, nombre in enumerate(productos[:10], 1):
        print(f"{numero}. {nombre}")

    print(f"\nTotal de productos: {len(productos)}")
    print("Escribe 'todos' para consultar el catálogo.")
    print("También puedes escribir el nombre del producto.")

    while True:

        entrada = input(
            "\nSelecciona un producto: "
        ).strip()

        if not entrada:
            print("Ingresa un nombre o número.")
            continue

        if entrada.lower() == "todos":

            print("\nCATÁLOGO COMPLETO")

            for numero, nombre in enumerate(productos, 1):
                print(f"{numero}. {nombre}")

            continue

        if entrada.lower() == "salir":
            raise SystemExit("Hasta pronto.")

        # Seleccionar mediante número
        if entrada.isdecimal():

            opcion = int(entrada)

            if not 1 <= opcion <= len(productos):
                print("Número de producto incorrecto.")
                continue

            producto = productos[opcion - 1]

        else:

            # Buscar coincidencias aproximadas
            coincidencias = process.extract(
                entrada.upper(),
                productos,
                scorer=fuzz.WRatio,
                processor=lambda x: x.upper(),
                limit=5,
                score_cutoff=60
            )

            if not coincidencias:
                print("No se encontraron productos similares.")
                continue

            if coincidencias[0][1] == 100:
                producto = coincidencias[0][0]

            else:

                print("\n¿Te refieres a alguno de estos productos?")

                for nombre, similitud, indice in coincidencias:
                    print(f"{indice + 1}. {nombre}")

                print("Escribe el número correspondiente.")
                continue

        print(f"\nAnalizando {producto}...")

        try:
            unidad = elegir_unidad(producto, medidas_archivo)
            resultado = analizar_producto(ventas, producto, 7, unidad=unidad)
            break

        except ValueError as error:
            print(f"No se pudo analizar: {error}")
            print("Selecciona otro producto o escribe salir para terminar.")

    # Información del establecimiento

    costo, inventario, historial = pedir_datos(resultado, tipo_negocio, accion)
    print("\n===================================")
    print("       ZERO WASTE ASSISTANT")
    print("    Asistente y simulador de ventas")
    print("===================================")

    print("\nProducto:", resultado["producto"])
    print("Escribe 'salir' para terminar.")
    print(generar_recomendaciones(resultado, inventario, costo, tipo_negocio, accion))
    
    while True:

        pregunta = input("\nAdministrador: ")

        if pregunta.lower().strip() == "salir":
            print("Hasta pronto.")
            break

        if not pregunta.strip():
            continue

                # Cambio inteligente de producto
        texto = pregunta.lower().strip()

        # Eliminar numeraciones y viñetas iniciales
        texto = re.sub(
            r"^\s*(?:\d+[.)]\s+|[-•*]\s+)",
            "",
            texto
        )

        # Limpiar signos y espacios innecesarios
        texto = texto.strip("¿?¡!. ")
        texto = re.sub(r"\s+", " ", texto)


        # Consultar el catálogo
        consultas_catalogo = [
            "ver todos los productos",
            "mostrar productos",
            "productos disponibles",
            "ver productos",
            "mostrar catalogo",
            "mostrar catálogo",
            "que productos tienes",
            "qué productos tienes",
            "lista de productos"
        ]

        if any(frase in texto for frase in consultas_catalogo):

            print("\nCATÁLOGO DE PRODUCTOS")

            for numero, nombre in enumerate(productos, 1):
                print(f"{numero}. {nombre}")

            print(f"\nTotal: {len(productos)} productos.")
            continue

        # Identificar solicitudes de cambio
        comandos = [
            "ahora quiero analizar",
            "quiero analizar",
            "quiero cambiar a",
            "cambiar de producto",
            "cambiar producto",
            "seleccionar producto",
            "analizar ahora",
            "ahora analiza",
            "analicemos",
            "cambiar a",
            "cambia a",
            "analiza",
            "analizar"
        ]

        comando = next(
            (c for c in comandos
             if texto == c or texto.startswith(c + " ")),
            None
        )

        if comando:

            busqueda = texto[len(comando):].strip()

            # Eliminar artículos innecesarios
            busqueda = re.sub(
                r"^(?:(?:el|la|los|las|un|una|producto|a)\s+)+",
                "",
                busqueda
            ).strip()

            nuevo_producto = None

            # Selección mediante número
            if busqueda.isdecimal():

                opcion = int(busqueda)

                if not 1 <= opcion <= len(productos):
                    print("Número de producto incorrecto.")
                    continue

                nuevo_producto = productos[opcion - 1]

            elif busqueda:

                # Buscar nombres similares
                coincidencias = process.extract(
                    busqueda.upper(),
                    productos,
                    scorer=fuzz.ratio,
                    processor=lambda x: x.upper().strip(),
                    limit=5,
                    score_cutoff=65
                )

                if not coincidencias:
                    print("No encontré un producto similar.")
                    print("Escribe 'ver productos' para consultar la lista.")
                    continue

                if coincidencias[0][1] == 100:
                    nuevo_producto = coincidencias[0][0]

                else:

                    print("\n¿A qué producto te refieres?")

                    opciones_validas = {}

                    for nombre, similitud, indice in coincidencias:

                        numero = indice + 1
                        opciones_validas[numero] = nombre
                        print(f"{numero}. {nombre}")

                    seleccion = input(
                        "\nSelecciona el número o escribe cancelar: "
                    ).strip()

                    if seleccion.lower() == "cancelar":
                        continue

                    if not seleccion.isdecimal():
                        print("Ingresa un número válido.")
                        continue

                    nuevo_producto = opciones_validas.get(
                        int(seleccion)
                    )

                    if nuevo_producto is None:
                        print("Selecciona una opción mostrada.")
                        continue

            else:
                print("Indica el nombre o número del producto.")
                print("Ejemplo: cambia a croissant.")
                continue


            if nuevo_producto == resultado["producto"]:
                print("Ya estamos analizando ese producto.")
                continue

            print(f"\nAnalizando {nuevo_producto}...")

            try:
                unidad_nueva = elegir_unidad(nuevo_producto, medidas_archivo)
                nuevo_resultado = analizar_producto(ventas, nuevo_producto, 7, unidad=unidad_nueva)
            except ValueError as error:
                print(f"No se pudo analizar: {error}")
                continue

            costo, inventario, historial = pedir_datos(nuevo_resultado, tipo_negocio, accion)
            resultado = nuevo_resultado
            producto = nuevo_producto
            print("\nProducto actualizado correctamente.")
            print(generar_recomendaciones(resultado, inventario, costo, tipo_negocio, accion))
            continue
        respuesta = consultar_simulacion(
            pregunta,
            resultado,
            costo=costo,
            inventario=inventario,
            accion=accion
        )

        if respuesta is None:

            respuesta = responder_ia(
                pregunta, historial
            )

        else:

            historial.append({
                "role": "user",
                "content": pregunta
            })

            historial.append({
                "role": "assistant",
                "content": respuesta
            })

        print("\nZeroWaste Assistant:", respuesta)
