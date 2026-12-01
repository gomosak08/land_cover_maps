# Segmentación semántica de coberturas terrestres con datos satelitales multibanda

## Resumen del proyecto

La cartografía de coberturas terrestres a partir de imágenes satelitales permite describir y monitorear la distribución de la vegetación, las zonas urbanizadas, los cuerpos de agua y otras clases del territorio. Sin embargo, la clasificación píxel a píxel presenta retos importantes: las imágenes combinan información espectral y ambiental de distinta naturaleza, y algunas clases ocupan una proporción mucho menor del área que otras. Como consecuencia, un modelo puede alcanzar buenos resultados globales y, al mismo tiempo, identificar deficientemente las clases menos representadas.

Este proyecto propone desarrollar y evaluar un flujo de trabajo de segmentación semántica para datos de teledetección multibanda. El sistema integra variables satelitales y ambientales, prepara pares de imágenes y máscaras de referencia, y entrena modelos convolucionales para asignar una clase a cada píxel. La atención metodológica se centra en el efecto del desequilibrio entre clases y en estrategias de entrenamiento que buscan mejorar el reconocimiento de las clases minoritarias.

> Este documento presenta la motivación y el diseño metodológico del proyecto. No reporta resultados experimentales ni afirma una mejora cuantitativa; estos deberán incorporarse una vez ejecutados y analizados los experimentos.

## 1. Planteamiento y motivación

Los productos de observación de la Tierra ofrecen información útil para caracterizar la superficie terrestre a escalas regionales. La combinación de bandas ópticas, índices espectrales y variables topográficas puede aportar señales complementarias para diferenciar coberturas que serían difíciles de separar utilizando una sola fuente de datos. Los modelos de segmentación profunda permiten explotar estas relaciones espaciales y espectrales, pero su desempeño depende de la calidad de las etiquetas, la representatividad de los datos y el tratamiento de las clases poco frecuentes.

En conjuntos de datos de cobertura terrestre, el desequilibrio puede inducir al modelo a favorecer las clases dominantes. Por ello, la exactitud global no es suficiente para caracterizar el desempeño: es necesario observar métricas por clase y evaluar explícitamente qué sucede con las clases minoritarias. Este proyecto aborda el problema mediante una representación multibanda y compara variantes de arquitectura y estrategias de muestreo, aumentación y ponderación de la función de pérdida.

## 2. Objetivo

### Objetivo general

Diseñar y evaluar un flujo de trabajo reproducible para la segmentación semántica de coberturas terrestres a partir de imágenes satelitales multibanda, estudiando estrategias para mitigar el desequilibrio entre clases y midiendo el desempeño mediante métricas globales y por clase.

### Objetivos específicos

- Construir un stack de datos geoespaciales para el área de estudio y el periodo definido, integrando bandas satelitales y variables ambientales complementarias.
- Generar muestras de entrenamiento y validación mediante el teselado espacial de imágenes y máscaras de referencia, con una codificación común de clases.
- Implementar modelos U-Net++ adaptados a entradas multibanda y comparar distintas formas de incorporar los canales de entrada.
- Evaluar estrategias de balanceo que incluyen muestreo ponderado, sobremuestreo de tiles con clases minoritarias, recortes centrados en dichas clases y ponderación de la pérdida.
- Comparar los experimentos utilizando IoU por clase y mIoU, conservando configuraciones, métricas y checkpoints para facilitar su análisis posterior.

## 3. Preguntas de investigación

El diseño experimental puede organizarse alrededor de las siguientes preguntas:

1. ¿Cómo varía el desempeño de segmentación al utilizar una entrada multibanda frente a una proyección inicial de los canales a tres bandas?
2. ¿Qué efecto tienen las estrategias de muestreo y los recortes dirigidos sobre el IoU de las clases minoritarias?
3. ¿Cómo cambia el equilibrio entre clases al combinar pesos de clase con funciones de pérdida alternativas?
4. ¿Las mejoras observadas en las clases minoritarias se mantienen sin deteriorar de forma sustancial el desempeño de las clases más frecuentes?

Estas preguntas son propuestas para estructurar el análisis; las respuestas deben basarse en los resultados obtenidos con los datos y configuraciones efectivamente ejecutados.

## 4. Datos de entrada

El diseño del flujo contempla un stack multibanda preparado en Google Earth Engine. El script incluido genera una composición para 2020 sobre un área definida mediante códigos WRS-2 y combina las siguientes fuentes y variables:

- **Sentinel-2 SR:** diez bandas ópticas, con filtrado de nubes y una composición temporal mediana.
- **Índices espectrales:** NDVI, EVI, NDWI y NBR.
- **Terreno:** elevación, pendiente, orientación, curvatura, rugosidad y un índice topográfico de humedad (TWI).
- **Agua superficial:** indicadores de agua permanente y estacional derivados de JRC.
- **Variables ambientales adicionales:** temperatura superficial (LST), humedad del suelo SMAP y altura del dosel.

El stack está concebido con 25 canales y se exporta como GeoTIFF. La máscara de referencia se proporciona por separado. Antes de entrenar, es necesario verificar que imagen y máscara estén correctamente alineadas espacialmente, que las unidades y resoluciones sean adecuadas y que los valores de las etiquetas correspondan a las clases previstas.

## 5. Metodología propuesta

### 5.1 Preparación de muestras

Un programa en C++ basado en GDAL lee el raster multibanda y la máscara, los divide en tiles de tamaño fijo y guarda cada muestra como un archivo NumPy. Las imágenes se almacenan con forma `(canales, alto, ancho)` y tipo `float32`; las máscaras, con forma `(alto, ancho)` y tipo `uint8`. Los tiles incompletos en los bordes se rellenan con ceros. El código remapea los valores originales de la máscara a siete etiquetas y omite los tiles cuya máscara remapeada queda completamente en cero.

La etiqueta 0 también puede representar valores originales no incluidos en el mapa de remapeo; por tanto, su significado debe comprobarse respecto de la codificación real de la máscara antes de interpretar los resultados como una clase semántica específica.

### 5.2 Normalización y partición

Se calculan estadísticas por banda para normalizar los canales de entrada, junto con pesos de clase a partir de la distribución observada en las máscaras. El flujo de entrenamiento separa datos de entrenamiento y validación mediante una proporción configurable y una semilla. Para evitar una evaluación optimista, la partición debe realizarse de forma que tiles espacialmente cercanos o derivados de una misma escena no filtren información entre ambos conjuntos; la estrategia concreta de partición debe documentarse en el estudio.

### 5.3 Modelos

Se utilizan variantes de U-Net++ implementadas con `segmentation-models-pytorch`:

- **Inflated:** adapta la primera convolución del encoder para aceptar directamente los 25 canales.
- **Projection:** proyecta inicialmente los canales multibanda a tres canales mediante una convolución 1×1 y alimenta con esa representación el encoder preentrenado.

La comparación de estas variantes permite estudiar dos maneras distintas de aprovechar un encoder con pesos preentrenados. La arquitectura, el encoder, el preentrenamiento y los hiperparámetros definitivos deberán consignarse junto con cada experimento.

### 5.4 Tratamiento del desequilibrio

El flujo contempla varias intervenciones, que pueden compararse individualmente o mediante experimentos controlados:

- **Muestreo aleatorio:** referencia de entrenamiento sin ponderación específica de tiles.
- **Muestreo ponderado y sobremuestreo de minoritarias:** aumentan la probabilidad de seleccionar tiles que contienen clases de interés.
- **Recortes dirigidos:** pueden centrar los crops en píxeles de clases minoritarias.
- **CutMix condicionado:** combina muestras mediante parches seleccionados con atención a la presencia de clases minoritarias.
- **Pérdidas ponderadas:** combina pesos derivados de la frecuencia de clase con multiplicadores manuales; también están contempladas pérdidas como CE, Focal y Tversky, así como una combinación focal/Tversky/Lovasz.

Para atribuir cambios de desempeño a una estrategia concreta, conviene mantener constantes los demás elementos del experimento y registrar claramente la configuración usada.

### 5.5 Entrenamiento y evaluación

El entrenador está implementado en PyTorch. Incluye semillas configurables, optimizador AdamW, calentamiento inicial de la tasa de aprendizaje, programación cosenoidal, precisión mixta opcional y recorte del gradiente. Durante la validación se calculan IoU por clase y mIoU; los mejores checkpoints se seleccionan conforme a la métrica configurada por el código.

La evaluación debe informar, como mínimo, el IoU de cada clase y el mIoU, además de la distribución de píxeles por clase y las configuraciones de cada corrida. Cuando sea posible, es recomendable reportar resultados para varias semillas, dispersión entre corridas y una evaluación final sobre un conjunto de prueba independiente.

## 6. Diseño experimental sugerido

Para estudiar los factores principales sin confundir sus efectos, se propone una comparación progresiva:

1. Establecer una línea base con muestreo aleatorio y una función de pérdida de referencia.
2. Comparar las variantes `inflated` y `projection` manteniendo iguales los datos y los hiperparámetros.
3. Evaluar por separado el muestreo ponderado, el sobremuestreo, los crops dirigidos y los pesos de clase.
4. Probar combinaciones seleccionadas de las estrategias que muestren resultados prometedores.
5. Repetir las configuraciones relevantes con distintas semillas y analizar las métricas por clase.

El registro experimental debe incluir la semilla, la partición utilizada, la variante del modelo, la pérdida, los pesos, el sampler, los parámetros de aumentación, el número de épocas y los resultados de validación. El código del proyecto genera registros de métricas y checkpoints en el directorio de resultados.

## 7. Alcance y consideraciones

Este repositorio contiene componentes para generar datos, crear tiles y entrenar modelos; por sí solo no constituye una validación científica completa ni una aplicación de clasificación lista para uso operativo. La calidad de las conclusiones dependerá, entre otros factores, de la procedencia y consistencia de las etiquetas, la alineación de los rasters, la definición de las clases, la independencia espacial de los conjuntos y la representatividad del área y periodo estudiados.

También es necesario distinguir entre el procesamiento descrito por el código y las decisiones que todavía requieren confirmación experimental. Por ejemplo, los valores remapeados y los multiplicadores de clases minoritarias son decisiones de configuración que deben justificarse con el conjunto de datos y no asumirse como universalmente óptimos.

## 8. Organización del repositorio

- `preprocesamiento/exportar_earth_engine.py`: construcción y exportación del stack mediante Google Earth Engine.
- `preprocesamiento/`: mosaico, rasterización, verificación, visualización y creación de pares NumPy. Consulta la [guía de preprocesamiento](docs/preprocesamiento.md).
- `model/compute_band_stats.py` y `model/compute_class_weights.py`: cálculo de estadísticas y pesos de clase.
- `model/data_loading.py`: carga de muestras, partición, recortes y aumentaciones.
- `model/model_creation.py`: construcción de las variantes del modelo.
- `model/loss_functions.py` y `model/samplers.py`: funciones de pérdida y estrategias de muestreo.
- `model/experiments_runner.py`: entrenamiento, validación y registro de experimentos.
- `model/metrics.py`: métricas de segmentación.

## 9. Próximos pasos para convertirlo en un artículo

1. Documentar el área de estudio, la fuente y fecha de las máscaras, y la definición semántica de cada clase.
2. Verificar y describir la alineación, resolución, valores nulos y procedimiento de normalización de cada banda.
3. Definir una partición espacial reproducible y reservar datos de prueba independientes.
4. Ejecutar una línea base y experimentos comparativos con varias semillas.
5. Presentar tablas de IoU por clase, mIoU y variabilidad; incluir matrices de confusión y mapas de predicción si están disponibles.
6. Analizar errores, limitaciones y posibles sesgos antes de formular conclusiones.

## Referencias técnicas

Las fuentes de datos y bibliotecas utilizadas por el flujo se describen en el código y en el README técnico del repositorio. Para una versión de artículo, se deberán añadir las referencias bibliográficas formales de los productos satelitales y ambientales, los conjuntos de etiquetas, U-Net++, las funciones de pérdida y las herramientas de software empleadas.
