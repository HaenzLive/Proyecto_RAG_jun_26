# Manual de Instalación — DocuMente IA (RAG Local)

## 1. Requisitos previos
- Python 3.10 o superior
- [Ollama](https://ollama.com) instalado en el sistema operativo
- Hardware mínimo recomendado: Intel Core i5 (10.ª gen. o superior), 16 GB RAM,
  GPU con 4 GB VRAM (opcional, acelera la inferencia), SSD

## 2. Clonar / descomprimir el repositorio
```bash
cd documente-ia
```

## 3. Crear y activar el entorno virtual
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

## 4. Instalar dependencias
```bash
pip install -r requirements.txt
```

## 5. Descargar el modelo de lenguaje local
```bash
ollama pull llama3.2:1b
```

## 6. Iniciar el servidor de inferencia local
```bash
ollama serve
```
Deje esta terminal abierta; la aplicación se conecta a `http://localhost:11434`.

## 7. Ejecutar la aplicación (en una segunda terminal, con el venv activado)
```bash
streamlit run app_dinamico.py
```

## 8. Uso
1. Abra el navegador en `http://localhost:8501`.
2. Cargue un PDF desde la barra lateral.
3. Espere el mensaje "¡Documento asimilado!".
4. Escriba su pregunta en el cuadro de chat.

## 9. Solución de problemas comunes
| Síntoma | Causa probable | Solución |
|---|---|---|
| Ícono rojo "Ollama no responde" | El servicio `ollama serve` no está activo | Ejecutar `ollama serve` en una terminal aparte |
| Respuestas muy lentas (> 10 s) | Modelo de mayor tamaño al recomendado | Confirmar uso de `llama3.2:1b` |
| "No tengo esa información" en todas las preguntas | El PDF no contiene el tema o el umbral de relevancia es muy alto | Revisar el PDF cargado o ajustar `UMBRAL_RELEVANCIA` en el código |
