# Kimmi — Roadmap 3: LLM agnóstico de proveedor y soporte macOS

> Documento de contexto para planificar e implementar por fases.
> No es un plan de ejecución: es la fuente de verdad para redactar planes
> (CreatePlan) **una fase a la vez**.
>
> Relacionado: [`ROADMAP.md`](ROADMAP.md) (i18n + latencia) y
> [`ROADMAP_2.md`](ROADMAP_2.md) (MQTT, jobs, research). Proyecto que depende de
> este roadmap: `~/Projects/interview-coach` (`PLAN.md` §12, práctica de
> entrevistas por voz).
>
> Última actualización: 2026-12-03

---

## 0. Decisiones tomadas

### Propuesta del usuario (aprobada)

1. **Kimmi agnóstico del modelo.** Poder cambiar entre modelos locales (Ollama) y
   modelos de Anthropic (Claude, con API key propia) cuando haga falta, sin tocar
   código.
2. **Kimmi corre también en macOS**, además de Windows 11. Mismo repo, mismas
   features donde sea posible; lo que no se pueda portar se desactiva con claridad.

### Matices (no negociables en el diseño)

1. **Local sigue siendo el default.** Claude es opt-in: sin `ANTHROPIC_API_KEY` o sin
   red, Kimmi funciona exactamente igual que hoy.
2. **Se elige el modelo por rol, no uno global.** El router de intents y el rewrite de
   follow-ups son llamadas cortas y frecuentes: deben poder quedarse en local aunque
   el modelo de conversación/tools sea Claude.
3. **Los embeddings no cambian.** ChromaDB + `nomic-embed-text` vía Ollama
   (`tools/memory.py`, `tools/search_codebase.py`). Anthropic no ofrece endpoint de
   embeddings y cambiarlos obligaría a reindexar la memoria.
4. **Sin regresión de latencia en local.** La capa nueva es un wrapper fino: mismas
   opciones (`keep_alive`, `num_ctx`, streaming) cuando el proveedor es Ollama.
5. **El contrato stdout `[Kimmi]:` con `desktop/bridge.py` no cambia.** El streaming
   de cualquier proveedor alimenta `speech.feed` y el print incremental igual que hoy.
6. **Lifecycle limpio** (regla transversal de ROADMAP_2 §0.1): los clientes HTTP del
   proveedor cloud se cierran al salir; nada de hilos colgados por un request en vuelo.
7. **macOS: primero "arranca", después "paridad".** Primero que el pipeline de voz
   funcione de punta a punta; después portar las tools una por una.

---

## 1. Objetivo de producto

| Feature | Resultado esperado |
|---|---|
| Cambio de proveedor | "Hey Kimmi, usa Claude" / "switch to local" → Kimmi confirma por voz y el siguiente turno usa ese proveedor. También desde el tray del desktop y por config. |
| Modelos por rol | Por ejemplo: router local (`qwen2.5:7b`), tools y chat con `claude-opus-5-5`, research en background con el proveedor que se pida (como hoy). |
| Fallback offline | Si Claude no responde (sin red, 5xx, sin key), el turno se resuelve en local y Kimmi lo dice en una frase. |
| macOS | En un Mac con Apple Silicon: wake word → STT → LLM → TTS funcionan, el HUD abre, MQTT y los toasts funcionan, y las tools no portables avisan en vez de fallar. |

---

## 2. Estado actual (baseline 2026-12-03)

### 2.1 Llamadas al LLM

Todas las llamadas son `ollama.chat` / `ollama.embeddings` directas, con opciones de
Ollama (`keep_alive`, `options.num_ctx`, `options.temperature`, `format`):

| Archivo | Uso | Detalles relevantes |
|---|---|---|
| `assistant.py` `stream_ollama_to_tts` | Respuesta de chat **en streaming** → TTS | Usa `FAST_MODEL`, `LLM_CHAT_OPTIONS`; imprime `[Kimmi]:` incremental (contrato con el bridge) |
| `assistant.py` `warmup` | Precarga de `FAST_MODEL` / `LLM_MODEL` | `num_predict: 1` |
| `tools/tool_calls.py` `request_tool_call` | Llamada con tools (no streaming) | `temperature: 0`, devuelve el shape de `ollama.chat` |
| `tools/tool_calls.py` `forced_tool_call` | Tool "forzada" (`exec_python_repl`) | **No usa `tool_choice`**: pide los argumentos vía `format=` (structured output) y fabrica un `tool_calls` |
| `tools/intent.py` | Router de intents | `format=_CLASSIFY_FORMAT`, `num_predict: 120` |
| `tools/followup.py` | Rewrite de follow-ups | `format=_REWRITE_FORMAT`, `temperature: 0` |
| `tools/soft_memory.py` | Extracción de hechos en background | `temperature: 0.1`, texto libre |
| `tools/robot_vision.py` `_to_english` | Traducción nombre/color | `format=`, `num_ctx: 4096` |
| `tools/fetch_web_docs.py` `_summarize` | Resumen de docs | texto libre |
| `tools/llm_cloud.py` | Research/competencia: `local` / `claude` / `chatgpt` | Claude por **HTTP crudo** (`urllib`), modelo default desactualizado `claude-sonnet-4-20250514`, `anthropic-version: 2023-06-01` |
| `tools/memory.py`, `tools/search_codebase.py` | Embeddings | Se quedan en Ollama (§0.3) |
| `tests/_common.py` `disable_thinking` | Monkeypatch de `ollama.chat` (`think=False`) | Se rompe si las llamadas dejan de pasar por `ollama.chat` |

Modelos: constantes en `assistant.py` (`LLM_MODEL = FAST_MODEL = "qwen2.5:7b"`), más
`KIMMI_RESEARCH_MODEL`, `KIMMI_LLM_MODEL`, `KIMMI_FAST_MODEL` y `KIMMI_CLAUDE_MODEL`
leídos en `llm_cloud.py`.

### 2.2 Dependencias de plataforma

| Área | Hoy | Archivo |
|---|---|---|
| Whisper (STT final + detector de idioma) | `device="cuda"`, `compute_type="float16"` **hard-coded** | `assistant.py` (`whisper_model`, `lang_detect_model`) |
| Kokoro TTS | `providers=["CUDAExecutionProvider", "CPUExecutionProvider"]`, ya hace fallback a CPU | `assistant.py` `_load_kokoro` |
| torch / Silero VAD | torch CUDA instalado a mano (README); `torch.hub.load` de Silero | `README.md`, `assistant.py` |
| Requirements | `onnxruntime-gpu==1.22.0` (CUDA 12). **Encoding mixto**: UTF-16LE sin BOM (`pip freeze` desde PowerShell) con líneas ASCII añadidas al final (`paho-mqtt`, `chromadb`) | `engine/requirements.txt` |
| Audio in | `PyAudio==0.2.14` (en macOS necesita `portaudio`) | `assistant.py` |
| Audio out | `sounddevice` (portable) | `audio_out.py` |
| Mosquitto | `shutil.which("mosquitto")` y luego rutas `C:\Program Files\…` solo en win32 | `desktop/mosquitto_supervisor.py` |
| Engine subprocess | Ya distingue `proj-env/Scripts/python.exe` vs `proj-env/bin/python` | `desktop/bridge.py` |
| Aspect lock del HUD | `WM_SIZING` vía `nativeEvent` (`windows_generic_MSG`) + `ctypes.windll`; en macOS el lock simplemente no actúa | `desktop/aspect_lock.py`, `desktop/app.py` |
| HUD | `QOpenGLWidget` pintado con `QPainter` (sin shaders GLSL propios) → bajo riesgo en macOS | `desktop/wave_gl.py` |
| `focus_window` | Win32 (`EnumWindows`/`SetForegroundWindow`); en Darwin devuelve "aún no está implementado" | `tools/focus_window.py` |
| `app_allowlist` / `launch_app` | Rutas `.exe` de Windows + `shutil.which`; terminal con fallback a `x-terminal-emulator`; **sin rama Darwin** | `tools/app_allowlist.py`, `tools/launch_app.py` |
| Portapapeles | `pyperclip` si está; si no, Win32 por `ctypes`. **`pyperclip` no está en requirements** | `tools/manage_clipboard.py` |
| `exec_python_repl` | Portable (usa `sys.executable`; solo bloquea `ctypes` en el código del usuario) | `tools/exec_python_repl.py` |
| Wake word | openWakeWord con `inference_framework="onnx"` (portable) | `assistant.py` |
| Docs | Comandos PowerShell (`proj-env\Scripts\Activate.ps1`) | `README.md`s |

---

## 3. Arquitectura objetivo (LLM)

```
engine/llm/
├── __init__.py        # get_llm(role) → Provider; registro de proveedores
├── types.py           # ChatMessage, ToolCall, ChatResult, StreamChunk (formato interno)
├── config.py          # carga llm.toml + env vars; roles → (provider, model, opciones)
├── ollama_provider.py # wrapper fino sobre ollama.chat (comportamiento actual)
├── anthropic_provider.py  # SDK oficial `anthropic`
└── fallback.py        # proveedor primario → local si falla
```

### 3.1 Interfaz

```python
class Provider(Protocol):
    name: str
    def chat(self, messages, *, tools=None, json_schema=None,
             max_tokens=None, temperature=None) -> ChatResult: ...
    def stream(self, messages, *, tools=None) -> Iterator[StreamChunk]: ...
    def warmup(self) -> None: ...
```

- **Formato interno = el de hoy** (mensajes `{"role", "content"}`, tools en formato
  Ollama/OpenAI `{"type": "function", "function": {...}}`, `tool_calls` como
  `{"function": {"name", "arguments"}}`). Así el código que consume las respuestas
  (`assistant.py`, `tool_calls.py`) cambia lo mínimo. Cada proveedor traduce hacia y
  desde su API.
- `json_schema` reemplaza al `format=` de Ollama (router, follow-up, traducción,
  tool forzada).
- `temperature` y opciones como `num_ctx` / `keep_alive` / `num_predict` son
  **pistas**: el proveedor Ollama las aplica y el de Anthropic ignora las que su API
  no acepta (ver §6.3).

### 3.2 Roles

| Rol | Hoy | Default propuesto | Cambiable en caliente |
|---|---|---|---|
| `router` (intent) | `FAST_MODEL` | local | no (config) |
| `followup` (rewrite) | modelo de tools | local | no (config) |
| `chat` (respuesta hablada) | `FAST_MODEL` | **activo** | sí |
| `tools` (function calling) | `LLM_MODEL` | **activo** | sí |
| `summarize` (`fetch_web_docs`) | `llm_model` | **activo** | sí |
| `memory_extract` (soft memory) | modelo configurado | local | no (config) |
| `translate` (`robot_vision`) | modelo configurado | local | no (config) |
| `research` (jobs) | parámetro `provider` del tool | sin cambios: el tool sigue eligiendo `local` / `claude` / `chatgpt` | — |

"**activo**" = el proveedor seleccionado por voz/tray/config ("local" o "claude").

### 3.3 Configuración

`engine/llm.toml` (fuera de git, con `llm.example.toml` versionado):

```toml
active = "local"            # "local" | "claude"

[local]
chat = "qwen2.5:7b"
tools = "qwen2.5:7b"

[claude]
chat = "claude-opus-5-5"
tools = "claude-opus-5-5"
effort = "low"             # voz: priorizar latencia

[roles]
router = "local"
followup = "local"
memory_extract = "local"
translate = "local"
```

Env vars (ganan sobre el archivo): `KIMMI_LLM_ACTIVE`, `KIMMI_LLM_<ROL>_MODEL`
(p. ej. `KIMMI_LLM_TOOLS_MODEL`). Se mantienen `KIMMI_LLM_MODEL` / `KIMMI_FAST_MODEL`
como alias de compatibilidad.

**API key:** `ANTHROPIC_API_KEY` (como hoy en `llm_cloud.py`) u opcionalmente el
llavero del sistema vía `keyring` (Windows Credential Manager / macOS Keychain).
Nunca en `llm.toml` ni en el repo.

---

## 4. Fases (orden de implementación)

| Fase | Contenido | Depende de |
|---|---|---|
| **A** | Capa `llm/` con proveedor Ollama solamente. Refactor sin cambio de comportamiento | — |
| **B** | Proveedor Anthropic (SDK oficial), traducción de formatos, streaming a TTS | A |
| **C** | Cambio en caliente (voz, tray, MQTT) + fallback offline | B |
| **D** | macOS: "arranca" (dependencias, dispositivos, audio, Mosquitto) | — (en paralelo con A–C) |
| **E** | macOS: paridad de tools y del HUD | D |

A–C y D–E son independientes: tocan archivos distintos salvo `assistant.py`
(llamadas al LLM vs. carga de modelos de audio). Si se hacen en paralelo, conviene
cerrar D antes de empezar B para no pisarse en `assistant.py`.

---

## 5. Fase A — Capa `llm/` (solo Ollama)

### 5.1 Objetivo

Que **ningún módulo** importe `ollama` para chat: todo pasa por `llm.get_llm(role)`.
El comportamiento, la latencia y los resultados de los evals no cambian.

### 5.2 Trabajo técnico

- Crear `engine/llm/` (`types.py`, `config.py`, `ollama_provider.py`, `__init__.py`).
- `OllamaProvider` reproduce exactamente las llamadas actuales: `keep_alive="24h"`,
  `options` (incluye `LLM_CHAT_OPTIONS`), `format=` desde `json_schema`, `stream=True`.
- Migrar los call sites de §2.1 (salvo embeddings): `assistant.py`
  (`stream_ollama_to_tts` → `stream_llm_to_tts`, `warmup`), `tool_calls.py`,
  `intent.py`, `followup.py`, `soft_memory.py`, `robot_vision.py`,
  `fetch_web_docs.py`, `llm_cloud.ollama_chat`.
- Constantes `LLM_MODEL` / `FAST_MODEL` → `llm/config.py` (roles).
- `tests/_common.py`: `disable_thinking` pasa a configurar el proveedor
  (`think=False` como opción del `OllamaProvider`) en vez de parchear `ollama.chat`.

### 5.3 Criterios de aceptación

- `grep -rn "ollama.chat" engine --include='*.py'` solo aparece en `llm/ollama_provider.py`.
- `tests/eval_intent.py` y `tests/eval_tools.py` dan los mismos resultados que antes del refactor.
- TTFT del chat (métrica `llm_ttft` de `perf.py`) sin regresión medible.

### 5.4 Fuera de alcance

Proveedor Anthropic, cambio en caliente, cambios de prompts.

---

## 6. Fase B — Proveedor Anthropic

### 6.1 Objetivo

Poder poner `active = "claude"` en `llm.toml` y que chat, tools y resúmenes
funcionen con Claude, hablando en streaming como hoy.

### 6.2 Trabajo técnico

- Dependencia: SDK oficial **`anthropic`** (Python). Nada de HTTP crudo.
- **Traducción de mensajes:**
  - El primer mensaje `system` → parámetro `system` de la API (Anthropic no acepta
    `role: "system"` como primer mensaje).
  - Turnos de tools: Ollama devuelve `tool_calls` sin id. El proveedor genera/guarda
    los `tool_use.id` y convierte los mensajes `role: "tool"` en bloques
    `tool_result` con `tool_use_id` dentro de un mensaje `user`.
- **Traducción de tools:** `{"type": "function", "function": {name, description,
  parameters}}` → `{name, description, input_schema}`. Parsear `tool_use.input`
  como dict (nunca comparar strings JSON).
- **Structured output** (`json_schema`): usar structured outputs
  (`output_config.format` / `client.messages.parse()`). Los schemas actuales
  (`_CLASSIFY_FORMAT`, `_REWRITE_FORMAT`, `_TRANSLATE_FORMAT`, `parameters` de las
  tools) pueden necesitar `additionalProperties: false` y `required` completos:
  normalizarlos en el proveedor.
- **Tool forzada** (`forced_tool_call`): seguir con el truco actual (pedir los
  argumentos por structured output y fabricar el `tool_calls`). **No** traducir a
  `tool_choice: {"type": "tool"}`: Claude Opus 5.5 y Sonnet 5.5 devuelven 400 con
  `tool_choice` `any`/`tool`.
- **Streaming:** `client.messages.stream(...)`, iterar los deltas de texto →
  `print` incremental + `speech.feed` + chequeo de barge-in (igual que
  `stream_ollama_to_tts`). Al haber barge-in, cerrar el stream.
- **Thinking y effort:**
  - Opus 5.5: el thinking **no se puede desactivar** (`disabled` → 400) y el effort
    default es `medium`. Para voz usar `output_config.effort = "low"` (configurable).
  - Los bloques de thinking vienen vacíos por defecto (no se leen en voz) y se
    devuelven tal cual en el historial dentro del mismo turno de tools.
- **Parámetros que no se envían a Claude:** `temperature` (Opus 5.5 lo rechaza, y
  desde la versión de API `2026-10-21` lo rechazan todos los modelos), `keep_alive`,
  `num_ctx`, `num_predict` (se mapea a `max_tokens`). Tampoco prefill de assistant.
- **`stop_reason`:** comprobar antes de leer `content`. Manejar `refusal`
  (frase corta hablada + fallback local) y `max_tokens`. Recomendado: fallback de
  modelo del lado del servidor (`fallbacks: "default"`, beta
  `server-side-fallback-2026-07-01`).
- **Prompt caching:** `assistant._build_messages` ya mantiene `[system] + history`
  estable entre turnos (para el KV cache de Ollama). Aprovecharlo con
  `cache_control` en el system prompt y las tools.
- **`llm_cloud.py`:** `claude_chat` pasa a usar `AnthropicProvider` (SDK, modelo
  default `claude-opus-5-5`, `KIMMI_CLAUDE_MODEL` como override). `openai_chat` queda
  como está (fuera de alcance; puede ser un `OpenAIProvider` más adelante).
- **Warmup:** con Claude no hay modelo que cargar. `warmup()` solo verifica la key
  (sin gastar tokens) y no bloquea el arranque.

### 6.3 Criterios de aceptación

- Con `active = "claude"`: chat hablado en streaming, una tool con confirmación
  (p. ej. `write_file`), `exec_python_repl` forzada, y una respuesta directa sin
  tool, en español e inglés.
- `tests/eval_tools.py` corre contra el proveedor Claude (con flag explícito, porque
  gasta tokens) y no empeora la tasa de aciertos frente a local.
- Sin `ANTHROPIC_API_KEY`: arranca en local y avisa una vez.

### 6.4 Riesgos

- **Latencia de red** en cada turno: mitigada por el filler existente
  (`arm_filler`, `_enqueue_filler`) y por `effort` bajo. Medir TTFT con `perf.py`.
- **Costo:** el router y el follow-up quedan en local por defecto. Loguear `usage`
  por turno en `perf.py`.
- **Prompts afinados para un 7B** (reglas muy prescriptivas en `system_prompt`):
  pueden empeorar resultados con Claude. Revisar los prompts por proveedor si los
  evals lo muestran.

---

## 7. Fase C — Cambio en caliente y fallback

### 7.1 Trabajo técnico

- **Comando de voz determinista** (sin LLM, como `match_language_switch` en
  `locale_config.py` y `apply_locale_switch` en `assistant.py`):
  `match_llm_switch(text)` reconoce "usa Claude", "cambia a local", "switch to
  Claude", "use local model"… Se evalúa antes del router; Kimmi confirma en el
  idioma activo ("Listo, ahora uso Claude").
- **Pregunta de estado:** "¿qué modelo estás usando?" → respuesta corta con
  proveedor y modelo.
- **MQTT** (prefijo `kimmi`):
  - `kimmi/llm/state` (retained): `{"active": "claude", "models": {...}, "online": true}`
  - `kimmi/llm/set`: `{"active": "local"}`, que publica el desktop
- **Desktop:** submenú "Model" en el tray (Local / Claude, con check en el activo,
  Claude deshabilitado sin key) y el modelo activo visible en la ventana de chat.
- **Fallback:** `llm/fallback.py` envuelve al proveedor activo. Ante error de red,
  timeout, 5xx o `refusal` sin fallback, repite el turno en local, dice una frase
  ("Claude no responde, sigo en local") y publica `kimmi/notify`. Reutilizar
  `tools/connectivity.py` para no reintentar cada turno si no hay red.
- **Persistencia:** el último proveedor elegido se guarda en `llm.toml` (o en un
  `state.json` aparte) y se restaura al arrancar.

### 7.2 Criterios de aceptación

- Cambio por voz, por tray y por `mosquitto_pub` a `kimmi/llm/set`, sin reiniciar el engine.
- Cortando la red con `active = "claude"`: el turno se responde en local con aviso.
- El HUD y el chat muestran siempre el proveedor real que respondió.

---

## 8. Fase D — macOS: "arranca"

### 8.1 Objetivo

En un Mac con Apple Silicon: `python app.py` en `desktop/` abre el HUD, levanta
Mosquitto y el engine, y se completa un turno de voz de punta a punta.

### 8.2 Trabajo técnico

- **Dependencias por plataforma:**
  - Reescribir `engine/requirements.txt` en **UTF-8** (hoy es UTF-16LE + ASCII
    mezclado).
  - Separar en `requirements-common.txt` + markers:
    `onnxruntime-gpu==1.22.0; sys_platform == "win32"` /
    `onnxruntime; sys_platform == "darwin"`.
  - torch: CUDA (índice cu121) en Windows, wheel por defecto de PyPI en macOS.
    Documentar ambos. Idealmente migrar a `uv` con `pyproject.toml` y fuentes por
    plataforma.
- **Selección de dispositivo** (`engine/device.py`, nuevo):
  - Whisper: `cuda/float16` si `ctranslate2.get_cuda_device_count() > 0`, si no
    `cpu/int8`. Override: `KIMMI_STT_DEVICE`, `KIMMI_STT_COMPUTE_TYPE`.
  - Kokoro: lista de providers según `onnxruntime.get_available_providers()`
    (`CUDAExecutionProvider` → `CoreMLExecutionProvider` → CPU). Medir si CoreML
    ayuda de verdad con Kokoro; si no, CPU.
  - Revisar `WHISPER_MODEL_SIZE` en CPU: `small` + detector `tiny` deberían bastar.
    Medir con `tests/eval_stt.py`. Alternativa para más velocidad: `mlx-whisper`
    (fase posterior, otra API).
  - Ajustar el texto de `warmup()` ("Whisper's CUDA allocation").
- **Audio in:** `brew install portaudio` antes de `pip install pyaudio`, o migrar la
  captura a `sounddevice` (ya es dependencia por `audio_out.py`) y quitar PyAudio.
  Permiso de micrófono para Terminal/IDE (System Settings → Privacy & Security).
- **Mosquitto:** `brew install mosquitto`. En `mosquitto_supervisor.py`, añadir
  candidatos para Darwin: `/opt/homebrew/sbin/mosquitto` (Apple Silicon) y
  `/usr/local/sbin/mosquitto` (Intel), ya que `sbin` no suele estar en el `PATH`.
- **Ollama:** app nativa de macOS (Metal). Mismos `ollama pull`. Verificar que
  `qwen2.5:7b` entra en la memoria unificada del Mac con margen para Whisper y Kokoro.
- **Docs:** comandos zsh junto a los de PowerShell en `engine/README.md` y
  `desktop/README.md`.

### 8.3 Criterios de aceptación

- Turno completo en macOS: wake word → ack → STT (es + en) → respuesta hablada.
- HUD animando estados por MQTT, toast de prueba (`KIMMI_MQTT_SMOKE_NOTIFY=1`) visible
  en el Centro de notificaciones.
- Windows sin regresiones (mismo setup CUDA).

### 8.4 Riesgos

- Latencia de STT en CPU mayor que en CUDA: medir y, si hace falta, bajar el modelo o
  pasar a `mlx-whisper`.
- `torch.hub.load` de Silero descarga en el primer arranque: documentar que hace falta red.

---

## 9. Fase E — macOS: paridad

### 9.1 Trabajo técnico

- **Capa de plataforma** `engine/platform_support/` con `windows.py` y `macos.py`
  para `focus_window`, `launch_app` y el portapapeles. Las tools llaman a la capa,
  no a `ctypes`.
- **`focus_window` (macOS):** AppleScript vía `osascript`
  (`tell application "<App>" to activate`; para una ventana por título, System
  Events). Requiere permiso de **Accesibilidad**. Si falta el permiso, avisar con
  claridad.
- **`app_allowlist` (macOS):** rama Darwin con `open -a "Visual Studio Code"`,
  `open -a Cursor`, `open -a "Google Chrome"` / Safari, `open -a Terminal` / iTerm.
  Respetar las env vars `KIMMI_*_PATH`. `KIMMI_BROWSER_PROFILE_WORK` con
  `--args --profile-directory=…` en Chrome.
- **Portapapeles:** añadir `pyperclip` a requirements (en macOS usa
  `pbcopy`/`pbpaste`). El fallback Win32 queda solo para Windows.
- **Registro de tools por plataforma:** `registry.py` oculta al LLM las tools que no
  tienen implementación en la plataforma actual, en vez de exponerlas y fallar.
- **Desktop:**
  - Aspect lock en macOS: reimplementar sin `WM_SIZING` (p. ej. corregir el tamaño en
    `resizeEvent`, o `NSWindow.contentAspectRatio` vía `pyobjc` si se quiere nativo).
    Verificar que `aspect_lock.py` importa sin error en macOS (`ctypes.wintypes`).
  - `QOpenGLWidget` + `QPainter`: verificar el render en Retina (`devicePixelRatio`) y
    que no hace falta un `QSurfaceFormat` específico (macOS llega hasta OpenGL 4.1
    core).
  - Tray y toasts (`QSystemTrayIcon`): verificar en la barra de menús.
- **Wake word:** verificar los 5 modelos `oww/*.onnx` en macOS (misma precisión con
  el micrófono del Mac).

### 9.2 Criterios de aceptación

- `focus_window`, `launch_app` y `manage_clipboard` funcionan en macOS para las apps
  del allowlist que existan en macOS.
- Las tools sin implementación en macOS no aparecen en el schema enviado al LLM.
- El HUD mantiene la proporción cuadrada al redimensionar en macOS.

---

## 10. Configuración y secretos

| Variable | Uso |
|---|---|
| `ANTHROPIC_API_KEY` | Proveedor Claude (o `keyring`) |
| `KIMMI_LLM_ACTIVE` | `local` / `claude` (gana sobre `llm.toml`) |
| `KIMMI_LLM_<ROL>_MODEL` | Modelo por rol |
| `KIMMI_CLAUDE_EFFORT` | `low` / `medium` / `high` para voz |
| `KIMMI_CLAUDE_MODEL` | Se mantiene (research en `llm_cloud.py`) |
| `KIMMI_STT_DEVICE` / `KIMMI_STT_COMPUTE_TYPE` | Override del autodetect de Whisper |

`llm.toml` y `state.json` en `.gitignore`. Versionar `llm.example.toml`.

---

## 11. Mapa de archivos

| Fase | Nuevos | Modificados |
|---|---|---|
| A | `engine/llm/{__init__,types,config,ollama_provider}.py` | `assistant.py`, `tools/{tool_calls,intent,followup,soft_memory,robot_vision,fetch_web_docs,llm_cloud}.py`, `tests/_common.py` |
| B | `engine/llm/anthropic_provider.py`, `llm.example.toml` | `llm/config.py`, `tools/llm_cloud.py`, `requirements` (`anthropic`), `perf.py` (usage) |
| C | `engine/llm/fallback.py` | `locale_config.py` (`match_llm_switch` + frases), `assistant.py`, `mqtt_bus.py`, `desktop/{app,mqtt_client,chat_window}.py` |
| D | `engine/device.py`, `requirements-*.txt` | `assistant.py` (carga de modelos), `desktop/mosquitto_supervisor.py`, READMEs |
| E | `engine/platform_support/{__init__,windows,macos}.py` | `tools/{focus_window,app_allowlist,launch_app,manage_clipboard,registry}.py`, `desktop/{aspect_lock,app}.py` |

---

## 12. Relación con otros proyectos

- **interview-coach** (`~/Projects/interview-coach/PLAN.md`): la práctica de
  entrevistas por voz usa Kimmi como capa de voz (STT/TTS). El entrevistador corre en
  interview-coach con Claude, así que **no depende** de la Fase B, pero sí se
  beneficia de D–E (practicar desde el Mac). La integración (import directo o
  cliente MCP en Kimmi) se decide allí.
- **Cliente MCP en Kimmi** (futuro, fuera de este roadmap): una vez que la capa
  `llm/` exista, encaja como otra fuente de tools en `registry.py`.
- **HP mini PC como "cerebro" de Kimmi** (futuro): Ollama y el almacenamiento podrían
  vivir allí. `llm/config.py` debe aceptar un host de Ollama configurable
  (`OLLAMA_HOST`) desde la Fase A.

---

## 13. Checklist de "definición de hecho" del Roadmap 3

- [ ] Ningún `ollama.chat` fuera de `llm/ollama_provider.py`.
- [ ] Evals de intent y tools sin regresión en local.
- [ ] Claude funciona en chat, tools, tool forzada y resúmenes, en es y en.
- [ ] Cambio de proveedor por voz, tray y MQTT, sin reinicio.
- [ ] Fallback a local con aviso cuando Claude no está disponible.
- [ ] Ninguna key en el repo ni en archivos versionados.
- [ ] Kimmi arranca y completa turnos de voz en macOS.
- [ ] Tools portadas o desactivadas limpiamente en macOS.
- [ ] Windows sin regresiones.
- [ ] READMEs con instrucciones para Windows y macOS.
