"""Aplicación conjunta Saber 11. Ejecutar: streamlit run app.py"""
from pathlib import Path
from io import BytesIO, StringIO
import csv
import unicodedata
import numpy as np
import pandas as pd
import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parent
MAX_ROWS = 20000
BATCH_SIZE = 2000
LABELS = {
    'edad': 'Edad en años',
    'cole_area_ubicacion': 'Zona del colegio',
    'cole_caracter': 'Carácter del colegio',
    'cole_depto_ubicacion': 'Departamento del colegio',
    'cole_jornada': 'Jornada del colegio',
    'cole_naturaleza': 'Naturaleza del colegio',
    'estu_dedicacionlecturadiaria': 'Lectura diaria por entretenimiento',
    'estu_horassemanatrabaja': 'Horas semanales de trabajo remunerado',
    'fami_cuartoshogar': 'Cuartos para dormir en el hogar',
    'fami_educacionmadre': 'Nivel educativo de la madre',
    'fami_educacionpadre': 'Nivel educativo del padre',
    'fami_estratovivienda': 'Estrato de la vivienda',
    'fami_numlibros': 'Cantidad de libros en el hogar',
    'fami_personashogar': 'Personas en el hogar',
    'fami_tienecomputador': '¿El hogar tiene computador?',
    'fami_tieneinternet': '¿El hogar tiene internet?',
    'estu_horastrabnoremu': 'Horas semanales de trabajo no remunerado',
    'estu_tiempocasaacole': 'Tiempo de desplazamiento al colegio',
    'estu_desplazacolegio': 'Medio de transporte al colegio',
}
PROFILE_NAMES = {
    0: 'Conectividad sin computador',
    1: 'Acceso tecnológico en educación oficial',
    2: 'Recursos educativos y tecnológicos limitados',
    3: 'Mayor disponibilidad de recursos en educación no oficial',
}
PROFILE_TEXT = {
    0: 'Grupo con acceso a internet y menor disponibilidad de computador. Predominan los colegios oficiales y los estratos 1 y 2.',
    1: 'Grupo con alta disponibilidad de computador e internet y asistencia a colegios oficiales.',
    2: 'Grupo con menor acceso a internet, computador y libros, y mayor presencia rural que los otros perfiles.',
    3: 'Grupo de colegios no oficiales con mayor disponibilidad relativa de recursos tecnológicos y educativos familiares.',
}
MODES = {
    'ingles': ('Desempeño en inglés', 'Estima uno de los niveles A−, A1, A2, B1 y B+ a partir de las características del estudiante.'),
    'matematicas': ('Puntaje de matemáticas', 'Estima el puntaje de matemáticas en la escala de 0 a 100.'),
    'perfiles': ('Clasificación de perfiles', 'Utiliza una red neuronal para predecir uno de los cuatro perfiles construidos mediante clustering.'),
    'clustering': ('Agrupación con KMeans', 'Asigna el estudiante al centroide más cercano del modelo original de clustering.'),
}

def key_text(value):
    """Admite diferencias de tildes, mayúsculas y espacios sin inventar categorías."""
    text = unicodedata.normalize('NFKD', str(value).strip())
    return ' '.join(''.join(c for c in text if not unicodedata.combining(c)).casefold().split())


def locate(*names):
    for name in names:
        if (ROOT / name).is_file():
            return ROOT / name
    raise FileNotFoundError('Falta en el repositorio: ' + names[0])


@st.cache_resource(show_spinner=False)
def load_bundle(mode):

    if mode == 'ingles':
        return {
            'model': joblib.load(
                locate('models/2_modelo_ingles_nn.pkl')
            )
        }

    if mode == 'perfiles':
        return {
            'model': joblib.load(
                locate('models/3_2_modelo-clasificacion-perfiles.pkl')
            )
        }

    if mode == 'matematicas':
        return {
            'model': joblib.load(
                locate('models/1_modelo_red_neuronal - copia.pkl')
            ),
            'scaler': joblib.load(
                locate('models/1_escalador_edad - copia.pkl')
            ),
            'columns': list(joblib.load(
                locate('models/1_columnas_modelo - copia.pkl')
            )),
        }

    return joblib.load(
        locate('models/3_1_KMeans_Perfiles.joblib')
    )


def get_schema(mode, bundle):
    """Obtiene las variables y categorías de los artefactos entrenados."""
    if mode in ('ingles', 'perfiles'):
        model = bundle['model']
        variables = list(model.feature_names_in_)
        schema = {}
        prep = model.named_steps['preprocesamiento']
        for _, transformer, columns in prep.transformers_:
            if hasattr(transformer, 'categories_'):
                for name, categories in zip(columns, transformer.categories_):
                    schema[name] = [str(x) for x in categories]
        schema = {name: schema.get(name) for name in variables}
        # El rango del escalador es el observado al ajustar el modelo final.
        scaler = prep.named_transformers_['numericas']
        age_range = (int(scaler.data_min_[0]), int(scaler.data_max_[0]))
        return schema, age_range
    if mode == 'matematicas':
        schema = {'edad': None}
        for col in bundle['columns']:
            if col == 'edad':
                continue
            variable = next((v for v in LABELS if col.startswith(v + '_')), None)
            if variable is None:
                raise ValueError('Columna del modelo no reconocida: ' + col)
            schema.setdefault(variable, []).append(col[len(variable) + 1:])
        scaler = bundle['scaler']
        return schema, (int(scaler.data_min_[0]), int(scaler.data_max_[0]))
    return {name: [str(x) for x in categories] for name, categories in bundle['categorias'].items()}, None


def validate_input(frame, schema, age_range):
    """Rechaza filas incompletas o desconocidas, sin imputar ni cambiar objetivos."""
    frame = frame.copy()
    headers = [str(c).strip().lstrip('\ufeff') for c in frame.columns]
    if len(set(headers)) != len(headers):
        return None, pd.DataFrame([{'Fila': 'Archivo', 'Variable': '', 'Problema': 'Hay nombres de columnas repetidos.'}])
    frame.columns = headers
    missing = [c for c in schema if c not in frame.columns]
    if missing:
        return None, pd.DataFrame([{'Fila': 'Archivo', 'Variable': c, 'Problema': 'Falta esta columna requerida.'} for c in missing])
    if frame.empty or len(frame) > MAX_ROWS:
        return None, pd.DataFrame([{'Fila': 'Archivo', 'Variable': '', 'Problema': f'El archivo debe contener entre 1 y {MAX_ROWS:,} estudiantes.'}])
    clean = frame[list(schema)].copy()
    errors = []
    for name, categories in schema.items():
        values = clean[name].astype('string').str.strip()
        if categories is None:
            nums = pd.to_numeric(values, errors='coerce')
            valid = nums.notna() & np.isfinite(nums) & (nums % 1 == 0)
            if age_range:
                valid &= nums.between(*age_range)
            for i in np.flatnonzero(~valid.to_numpy()):
                errors.append({'Fila': int(i) + 2, 'Variable': name, 'Problema': f'Ingrese una edad entera entre {age_range[0]} y {age_range[1]}.'})
            clean[name] = nums
        else:
            # La coincidencia exacta tiene prioridad si dos categorías normalizadas coinciden.
            lookup = {}
            for option in categories:
                lookup.setdefault(key_text(option), []).append(option)
            def resolve(value):
                if pd.isna(value) or value == '':
                    return None
                if value in categories:
                    return value
                matches = lookup.get(key_text(value), [])
                return matches[0] if len(matches) == 1 else None
            canonical = values.map(resolve)
            for i in np.flatnonzero(canonical.isna().to_numpy()):
                shown = values.iloc[i]
                errors.append({'Fila': int(i) + 2, 'Variable': name, 'Problema': 'Valor vacío o categoría no reconocida: ' + str(shown)[:90]})
            clean[name] = canonical
    if errors:
        return None, pd.DataFrame(errors)
    if 'edad' in clean:
        clean['edad'] = clean['edad'].astype(int)
    return clean, pd.DataFrame()


def math_features(frame, bundle):
    encoded = pd.DataFrame(0.0, index=frame.index, columns=bundle['columns'])
    encoded['edad'] = bundle['scaler'].transform(frame[['edad']])[:, 0]
    for name in frame.columns:
        if name == 'edad':
            continue
        for value in frame[name].unique():
            column = f'{name}_{value}'
            if column not in encoded.columns:
                raise ValueError('Categoría no incluida en el modelo de matemáticas: ' + column)
            encoded.loc[frame[name] == value, column] = 1.0
    return encoded


def kmeans_features(frame, bundle):
    # Replica las categorías completas, los ordinales y los pesos del notebook original.
    original = frame.copy()
    for name, categories in bundle['categorias'].items():
        original[name] = pd.Categorical(original[name], categories=categories)
    encoded = pd.get_dummies(original, columns=bundle['variables_binarias'], drop_first=True, dtype=int)
    encoded = pd.get_dummies(encoded, columns=bundle['variables_multiclase'], drop_first=False, dtype=int).astype(float)
    for name, levels in bundle['orden'].items():
        encoded = encoded.drop(columns=[c for c in encoded if c.startswith(name + '_')])
        mapping = {value: i / (len(levels) - 1) for i, value in enumerate(levels)}
        encoded[name] = original[name].map(mapping).astype(float)
    for name in bundle['variables_multiclase']:
        if name not in bundle['orden']:
            columns = [c for c in encoded if c.startswith(name + '_')]
            encoded[columns] /= np.sqrt(2)
    return encoded.reindex(columns=bundle['columnas_modelo'])


def predict(mode, frame, bundle):
    chunks = []
    for start in range(0, len(frame), BATCH_SIZE):
        batch = frame.iloc[start:start + BATCH_SIZE]
        if mode == 'matematicas':
            values = np.clip(bundle['model'].predict(math_features(batch, bundle)), 0, 100)
        elif mode == 'clustering':
            values = bundle['modelo'].predict(kmeans_features(batch, bundle))
        else:
            values = bundle['model'].predict(batch)
        chunks.append(np.asarray(values))
    return np.concatenate(chunks)


def make_results(mode, original, predictions):
    result = original.copy().reset_index(drop=True)
    def add(name, values):
        # Conserva cualquier columna anterior, incluidos identificadores y objetivos reales.
        target = name
        count = 2
        while target in result.columns:
            target = f'{name}_{count}'; count += 1
        result[target] = values
    if mode == 'ingles':
        add('prediccion_ingles', predictions)
    elif mode == 'matematicas':
        add('puntaje_matematicas_estimado', np.round(predictions.astype(float), 2))
    else:
        add('perfil_estimado', predictions.astype(int))
        add('nombre_perfil', [PROFILE_NAMES[int(x)] for x in predictions])
    return result


def read_table(raw, name):
    if name.lower().endswith('.xlsx'):
        frame = pd.read_excel(BytesIO(raw), dtype=str, keep_default_na=False)
    else:
        for encoding in ('utf-8-sig', 'cp1252'):
            try:
                text = raw.decode(encoding); break
            except UnicodeDecodeError:
                continue
        else:
            raise ValueError('No se pudo leer la codificación del CSV.')
        try:
            delimiter = csv.Sniffer().sniff(text[:8192], delimiters=',;\t').delimiter
        except csv.Error:
            delimiter = ','
        headers = next(csv.reader(StringIO(text), delimiter=delimiter))
        names = [h.strip().lstrip('\ufeff') for h in headers]
        if len(set(names)) != len(names):
            raise ValueError('El CSV contiene nombres de columnas repetidos.')
        frame = pd.read_csv(StringIO(text), sep=delimiter, dtype=str, keep_default_na=False)
    return frame


def csv_bytes(frame):
    return frame.to_csv(index=False).encode('utf-8-sig')


def form_groups(schema):
    groups = [('Colegio', [c for c in schema if c.startswith('cole_')]),
              ('Hogar', [c for c in schema if c.startswith('fami_')]),
              ('Estudiante', [c for c in schema if not c.startswith(('cole_', 'fami_'))])]
    return [(name, cols) for name, cols in groups if cols]


def render_result(mode, values):
    if mode == 'ingles':
        st.success(f'Nivel estimado de inglés: **{values[0]}**')
        st.caption('F1 macro promedio de validación: 0,3410. Es una estimación del modelo, no el resultado de una prueba de inglés.')
    elif mode == 'matematicas':
        st.metric('Puntaje estimado en matemáticas', f'{float(values[0]):.1f} / 100')
        st.caption('Error absoluto medio reportado: aproximadamente 8,9 puntos. Este promedio no define un intervalo de confianza individual.')
    else:
        group = int(values[0])
        st.success(f'Perfil {group} · {PROFILE_NAMES[group]}')
        st.write(PROFILE_TEXT[group])
        st.caption('La descripción resume tendencias del grupo y no determina las características de cada estudiante.')


def main():
    st.set_page_config(page_title='Saber 11 | Perfiles y aprendizaje', page_icon='📚', layout='wide')
    st.markdown('''<style>
    .stApp {background: #f5f7fa;}
    .block-container {max-width: 1160px; padding-top: 2rem;}
    h1,h2,h3 {color: #143c48;}
    div[data-testid="stForm"] {background: white; border: 1px solid #dbe4e8; border-radius: 16px; padding: 1.4rem;}
    .hero {background: #143c48; border-radius: 18px; padding: 28px 32px; margin-bottom: 24px; color: white;}
    .hero h1 {color: white; margin: 0; font-size: 2.1rem;}
    .hero p {color: #d5e6e9; margin-bottom: 0;}
    </style>''', unsafe_allow_html=True)
    st.markdown('<div class="hero"><p>PROYECTO DE MINERÍA DE DATOS · SABER 11 · 2025-2</p><h1>Perfiles y aprendizaje</h1><p>Explora estimaciones de desempeño y perfiles a partir del contexto familiar y escolar.</p></div>', unsafe_allow_html=True)
    with st.sidebar:
        st.header('Explorar modelos')
        mode = st.radio('Selecciona un análisis', list(MODES), format_func=lambda x: MODES[x][0])
        st.divider()
        st.caption('Cateryne Quintero Cano\n\nYubeidys Martínez Hernández\n\nDairo Alberto Herrera Escobar')
        st.caption('Maestría en Ciencia de Datos · Minería de Datos')
    st.header(MODES[mode][0]); st.write(MODES[mode][1])
    try:
        bundle = load_bundle(mode)
        schema, age_range = get_schema(mode, bundle)
    except Exception as error:
        st.error('No se pudo cargar este modelo. Revisa los archivos y las versiones de las dependencias del repositorio.')
        with st.expander('Detalle para el equipo'):
            st.code(str(error))
        st.stop()
    individual, massive, about = st.tabs(['Un estudiante', 'Carga masiva', 'Acerca del modelo'])
    with individual:
        st.write('Completa las características y consulta la estimación.')
        with st.form('form_' + mode):
            answers = {}
            for title, variables in form_groups(schema):
                st.subheader(title)
                cols = st.columns(2)
                for i, name in enumerate(variables):
                    container = cols[i % 2]
                    if schema[name] is None:
                        answers[name] = container.number_input(LABELS[name], min_value=age_range[0], max_value=age_range[1], value=max(age_range[0], min(17, age_range[1])), step=1, key=mode + name)
                    else:
                        answers[name] = container.selectbox(LABELS.get(name, name), schema[name], key=mode + name)
            submitted = st.form_submit_button('Consultar estimación', type='primary')
        if submitted:
            frame = pd.DataFrame([answers]); clean, errors = validate_input(frame, schema, age_range)
            if not errors.empty:
                st.error('Revisa las respuestas.'); st.dataframe(errors, hide_index=True)
            else:
                with st.spinner('Generando resultado…'):
                    predictions = predict(mode, clean, bundle)
                render_result(mode, predictions)
                st.download_button('Descargar esta estimación', csv_bytes(make_results(mode, frame, predictions)), file_name=f'resultado_{mode}.csv', mime='text/csv', key='one_' + mode)
    with massive:
        st.subheader('Consulta varios estudiantes a la vez')
        st.write(f'Usa una fila por estudiante y las columnas de la plantilla de este modelo. Se admiten CSV y Excel (.xlsx), hasta {MAX_ROWS:,} filas por archivo.')
        example = {name: (17 if options is None else options[0]) for name, options in schema.items()}
        c1, c2 = st.columns(2)
        c1.download_button('Descargar plantilla vacía', csv_bytes(pd.DataFrame(columns=list(schema))), file_name=f'plantilla_{mode}.csv', mime='text/csv', key='template_' + mode)
        c2.download_button('Descargar ejemplo de formato', csv_bytes(pd.DataFrame([example])), file_name=f'ejemplo_{mode}.csv', mime='text/csv', key='sample_' + mode)
        with st.expander('Consultar columnas y valores permitidos'):
            st.dataframe(pd.DataFrame([{'Columna': name, 'Significado': LABELS.get(name, name), 'Valores': ' | '.join(options) if options else f'Entero entre {age_range[0]} y {age_range[1]}'} for name, options in schema.items()]), hide_index=True, width='stretch')
        uploaded = st.file_uploader('Carga tu archivo de estudiantes', type=['csv', 'xlsx'], key='upload_' + mode, help='Las variables objetivo no son necesarias. Puedes conservar una columna de identificación para relacionar los resultados.')
        if uploaded:
            if uploaded.size > 25 * 1024 * 1024:
                st.error('El archivo supera 25 MB. Divídelo en archivos más pequeños.')
            else:
                try:
                    raw = read_table(uploaded.getvalue(), uploaded.name)
                    clean, errors = validate_input(raw, schema, age_range)
                except Exception as error:
                    st.error('No se pudo interpretar el archivo. Comprueba el formato y los encabezados.'); st.caption(str(error))
                else:
                    if not errors.empty:
                        st.error(f'Hay {len(errors):,} problemas que debes corregir antes de ejecutar. La fila 2 corresponde al primer estudiante del archivo.')
                        st.dataframe(errors.head(100), hide_index=True, width='stretch')
                        st.download_button('Descargar listado de errores', csv_bytes(errors), file_name='errores_validacion.csv', mime='text/csv')
                    else:
                        st.success(f'Archivo válido · {len(clean):,} estudiantes · {len(schema)} variables requeridas')
                        st.dataframe(raw.head(10), hide_index=True, width='stretch')
                        if st.button('Generar predicciones del archivo', type='primary', key='batch_' + mode):
                            with st.spinner('Procesando estudiantes por lotes…'):
                                predictions = predict(mode, clean, bundle)
                                results = make_results(mode, raw, predictions)
                            st.success(f'Proceso completo: {len(results):,} resultados.')
                            if mode != 'matematicas':
                                categories = pd.Series(predictions).astype(str).value_counts().sort_index()
                                st.bar_chart(categories)
                            else:
                                st.metric('Puntaje estimado promedio', f'{np.mean(predictions):.1f} / 100')
                            st.dataframe(results.head(100), hide_index=True, width='stretch')
                            st.download_button('Descargar todos los resultados', csv_bytes(results), file_name=f'resultados_{mode}.csv', mime='text/csv', key='results_' + mode)
        st.caption('La aplicación no guarda los archivos cargados en el repositorio. Evita incluir nombres, documentos u otros datos personales que no sean necesarios.')
    with about:
        st.subheader('Qué significa esta estimación')
        if mode == 'ingles':
            st.write('Red neuronal con capas ocultas de 16 y 8 neuronas. F1 macro promedio: 0,3410; exactitud promedio: 46,20 %, en validación cruzada estratificada de 10 particiones.')
            st.write('La preparación del CSV y la selección de variables se realizaron previamente sobre el conjunto completo. No se reservó una prueba final independiente. Los resultados son una comparación interna y no certifican desempeño futuro.')
        elif mode == 'matematicas':
            st.write('Red neuronal de regresión para estimar el puntaje de matemáticas. Evaluación de prueba reportada: MAE 8,91 puntos y RMSE 11,17. Las predicciones se limitan a la escala oficial de 0 a 100.')
        elif mode == 'perfiles':
            st.write('Red neuronal de clasificación con capas de 8 y 4 neuronas. Predice etiquetas generadas previamente por KMeans; reproducir esas etiquetas no equivale a predecir desempeño académico.')
        else:
            st.write('KMeans con cuatro grupos, codificación mixta y ponderación de las variables categóricas. Silueta reportada: 0,1216, que indica baja separación entre grupos; los perfiles se utilizan con fines descriptivos.')
        if mode in ('perfiles', 'clustering'):
            for group, title in PROFILE_NAMES.items():
                st.markdown(f'**Perfil {group} · {title}**'); st.write(PROFILE_TEXT[group])
            st.info('KMeans asigna por distancia a centroides; el clasificador aprende a reproducir las etiquetas. Pueden diferir para algunos estudiantes.')
        st.write('Las relaciones son predictivas o descriptivas, no causales. Las estimaciones no deben decidir por sí solas el acceso a oportunidades educativas.')
        st.caption('Fuente: notebooks y modelos elaborados por el equipo con datos Saber 11 del periodo 2025-2.')
    st.divider()
    st.caption('Proyecto académico · Las estimaciones complementan la interpretación del contexto educativo y no sustituyen una evaluación del estudiante.')


if __name__ == '__main__':
    main()
