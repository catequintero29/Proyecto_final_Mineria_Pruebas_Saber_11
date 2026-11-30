# Minería de Datos – Análisis y predicción de resultados en Pruebas Saber 11

## Descripción del proyecto

Proyecto académico desarrollado en el marco de la Maestría en Ciencia de Datos, para la asignatura Minería de Datos.

El proyecto busca identificar patrones en las características sociodemográficas, familiares y educativas de los estudiantes que presentan las pruebas Saber 11 en Colombia, así como desarrollar modelos predictivos que contribuyan a la comprensión del desempeño académico y la caracterización de perfiles estudiantiles.

## Objetivos

- **Regresión:** predecir el puntaje de matemáticas de los estudiantes.
- **Clasificación:** predecir el nivel de desempeño en inglés.
- **Clustering:** identificar perfiles de estudiantes con condiciones familiares y recursos educativos similares.
- **Clasificación de perfiles:** asignar nuevos estudiantes a los perfiles identificados mediante clustering.

## Fuente de datos

Se utilizaron datos de las pruebas Saber 11 del periodo 2025-2, publicados por el Instituto Colombiano para la Evaluación de la Educación (ICFES).

## Metodología

El proyecto se desarrolló siguiendo la metodología **CRISP-DM**, contemplando las siguientes fases:

1. Comprensión del negocio.
2. Comprensión de los datos.
3. Preparación de los datos.
4. Modelamiento.
5. Evaluación.
6. Despliegue.

Se implementaron técnicas de minería descriptiva y predictiva, incluyendo selección de características, transformación de variables, aprendizaje supervisado y no supervisado, ensambles, validación de modelos y análisis de posibles sesgos asociados al género en la segmentación y clasificación de perfiles.

## Tecnologías utilizadas

- Python
- Google Colab
- Pandas y NumPy
- Scikit-learn
- Matplotlib y Seaborn
- GitHub
- Streamlit

## Despliegue

El proyecto integra los modelos descriptivos y predictivos seleccionados en una única aplicación web desarrollada con Streamlit.

La aplicación permite realizar análisis individuales y masivos mediante cuatro funcionalidades:

- Predicción del puntaje de matemáticas.
- Predicción del nivel de desempeño en inglés.
- Clasificación predictiva de perfiles estudiantiles mediante una red neuronal.
- Asignación de perfiles estudiantiles mediante el modelo K-means.

Además, permite descargar plantillas de entrada, validar la información ingresada y exportar los resultados obtenidos.

**Acceso a la aplicación:**

[Aplicación interactiva – Minería de Datos Saber 11](https://proyectofinalmineriapruebassaber11-irgqvqkwovnqguu66nrk7l.streamlit.app/)

## Consideraciones éticas

Los modelos tienen un propósito académico y exploratorio. Sus resultados deben interpretarse como herramientas de apoyo al análisis de información educativa y no como mecanismos para limitar oportunidades, estigmatizar estudiantes o determinar sus capacidades individuales.

## Equipo de trabajo

Proyecto desarrollado por: Cateryne Quintero Cano, Yubeidys Martínez Hernández, Dairo Alberto Herrera Escobar

Asignatura: Minería de Datos  
Año: 2026
