<div align="center">

# 🎵 Semantic Sonifier

### *Hear the Image — Transform Pictures into Music*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-BLIP--2%20%7C%20CLIP%20%7C%20MusicGen-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](#-license--model-notice)

> **Convert images into music that matches their content and mood.**  
> Semantic Sonifier chains three pretrained AI models to let you *hear* what an image feels like.

</div>

---

## Two ways to explore an image

An image caption can describe rain without explaining whether the scene feels restful or bleak. Semantic Sonifier keeps that distinction visible.

- **Legacy** is the default. The original caption, CLIP mood scores and mapping rules drive the existing MusicGen workflow without any LLM key.
- **Intelligent** adds a separate text analysis view. Compare rule-based cues, a validated interpretation and a retrieval-assisted result. Review evidence, tool calls, revisions, elapsed time and reported tokens. When a provider fails, the original visual evidence stays available.

```mermaid
flowchart LR
  Image --> Vision[BLIP-2 and CLIP]
  Vision --> Rules[Existing rules]
  Rules --> MusicGen
  Vision --> Context
  Preferences --> Context
  Context --> Planner[Optional tool selection]
  Planner --> Knowledge[Local FAISS]
  Knowledge --> Director[Gemini or Ollama]
  Context --> Director
  Director --> Validation
  Validation --> Score
  Score -->|bounded feedback| Director
  Score --> Dashboard
```

The engineering work here covers integration, [prompt and context design](docs/PROMPT_ENGINEERING.md), retrieval, typed tools, memory and evaluation. All foundation models are pretrained by their respective providers.

## 📖 Overview

**Semantic Sonifier** is a multimodal AI pipeline. It looks at an image, works out **what is in it** and **how it feels**, and generates a short piece of music to match.

It combines three pretrained models, with no training required:

- **BLIP-2** describes the scene
- **CLIP** detects the mood
- **MusicGen** composes music from a text prompt built from both

A stormy sea and a sunny picnic produce very different music, and nobody has to choose the music by hand.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 **Image Understanding** | BLIP-2 generates a natural-language caption of the scene |
| 🌊 **Zero-Shot Mood Detection** | CLIP scores the image against 16 mood tags with no extra training |
| 🎼 **Prompt Engineering** | Caption, top moods and rule-based instrument hints become a MusicGen prompt |
| 🎹 **Text-to-Music** | MusicGen-small generates 32 kHz audio, from 1 to 30 seconds |
| 🧩 **Modular Pipeline** | Separate wrappers for each model, with a common base class |
| 🖥️ **CLI, API & Web UI** | Command-line demo, FastAPI backend and a Streamlit interface |
| ⚙️ **CPU / GPU Support** | Automatic device selection, plus a CPU-friendly config |
| 🔒 **Safe Uploads** | JPEG/PNG validation, and uploaded images are deleted after processing |
| 💾 **Memory-Aware** | Models load on demand and can be unloaded to free memory |

---

## 🗺️ How It Works

```
 ┌─────────────────────────────────────────────────────────────┐
 │                       INPUT IMAGE                           │
 └───────────────┬─────────────────────────────┬───────────────┘
                 │                             │
                 ▼                             ▼
 ┌───────────────────────────┐   ┌───────────────────────────────┐
 │          BLIP-2           │   │             CLIP              │
 │   "What is in the image?" │   │      "How does it feel?"      │
 │                           │   │                               │
 │ caption:                  │   │ zero-shot over 16 mood tags   │
 │ "a mountain with a lake   │   │ top moods:                    │
 │  at sunset"               │   │ peaceful, serene, calm        │
 └─────────────┬─────────────┘   └───────────────┬───────────────┘
               │                                 │
               └───────────────┬─────────────────┘
                               ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                      PROMPT BUILDER                         │
 │  • Primary mood + caption                                   │
 │  • Secondary mood (if its score is above 0.2)               │
 │  • Instrument / genre hint from keyword rules               │
 └─────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                         MUSICGEN                            │
 │   Text prompt → audio tokens (EnCodec) → 32 kHz waveform    │
 └─────────────────────┬───────────────────────────────────────┘
                       │
                       ▼
 ┌─────────────────────────────────────────────────────────────┐
 │                       OUTPUT AUDIO                          │
 │            Normalized .wav file  |  Web playback            │
 └─────────────────────────────────────────────────────────────┘
```

### Why three models?

| Model | Knows | Cannot do |
|---|---|---|
| **BLIP-2** | *What* is in the image | Describe feeling |
| **CLIP** | *How well* an image matches a concept like "serene" | Write a description |
| **MusicGen** | How to compose music | Understand anything but text |

Chaining pretrained models avoids requiring paired training data here. Text is the bridge between the vision models and the music model.

---

## 🧠 Image-to-Music Mapping Rules

### Mood tags (CLIP)

CLIP compares the image with each of these 16 mood words, applies a softmax to get probabilities, and keeps the top 3:

`serene` · `happy` · `melancholic` · `energetic` · `peaceful` · `chaotic` · `mysterious` · `romantic` · `dramatic` · `calm` · `joyful` · `somber` · `intense` · `light` · `dark` · `dreamy`

### Prompt structure

| Part | Template |
|---|---|
| Base | `A {primary_mood} piece of music for {caption}` |
| Secondary mood | `with elements of {mood}` (added if its score is above 0.2) |
| Instrument hint | Chosen by the rules below |

### Instrument hint rules

| Caption contains | Mood | Hint added to the prompt |
|---|---|---|
| forest, mountain, ocean, river, nature | peaceful / serene / calm | ambient pads and gentle flutes |
| forest, mountain, ocean, river, nature | dramatic / intense | epic orchestral strings and horns |
| city, building, street, urban | energetic / chaotic | electronic beats and synth bass |
| city, building, street, urban | melancholic / somber | slow piano and distant city sounds |
| person, people, portrait, face | happy / joyful | upbeat acoustic guitar and light percussion |
| person, people, portrait, face | mysterious / dreamy | ethereal vocals and reverbed textures |

### Generation settings

| Setting | Value |
|---|---|
| Sampling | `do_sample=True`, `temperature=0.8` |
| Sample rate | 32,000 Hz |
| Default / max length | 10 s / 30 s |
| Post-processing | Peak normalization to avoid clipping |

---

## Project structure

| Directory | Responsibility |
| --- | --- |
| models/ | Existing BLIP-2, CLIP, MusicGen wrappers and SemanticSonifier |
| api/ and web/ | FastAPI services and Streamlit views |
| utils/ | YAML configuration, device selection and rotating logs |
| src/llm/ | SDK adapters, prompts, budgets, settings and strict scene schema |
| src/agents/ | Bounded tool selection, retries, repair, scoring and refinement |
| src/rag/ and src/memory/ | Local reference retrieval and expiring sessions |
| evaluation/ and tests/ | Benchmark, synthetic inputs, human rating form and offline tests |

The src package bridges the original root directories so existing Python imports continue to work. See [architecture](docs/ARCHITECTURE.md) for runtime and deployment boundaries.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.10+**
- **pip** and a virtual environment
- A **GPU is recommended**. BLIP-2 (2.7B parameters) is the heaviest model. CPU works but is slow.
- Internet access on first run, to download model weights from Hugging Face

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/kaushik6g/Semantic-Sonifier.git
cd Semantic-Sonifier

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt "torch==2.9.1" "torchaudio==2.9.1" "transformers<5" "numpy<2" pyyaml
```

### Hosted validation

See the [live checks and limitations](docs/LIVE_VALIDATION.md). The Intelligent dashboard also accepts a caption and precomputed mood scores without loading the vision models. A caption-only run does not establish image inference quality.

### Optional intelligent mode

Use a separate Python 3.10 environment for this configuration. Install the original requirements first with compatible ranges, then install the optional web and SDK versions. Keep the legacy environment unchanged. The two FastAPI pins cannot be resolved in a single pip invocation.

```powershell
python -m pip install -r requirements.txt "torch==2.9.1" "torchaudio==2.9.1" "transformers>=4.48,<5" "numpy>=1.25,<2" "pydantic>=2.10,<3" pyyaml
python -m pip install -r requirements-llm.txt -r requirements-rag.txt
python -m pip check
$env:LLM_ENABLED="true"
$env:LLM_PROVIDER="ollama"
$env:OLLAMA_MODEL=Read-Host "Installed local Ollama model tag"
$env:AGENT_ENABLED="true"
$env:EVALUATION_ENABLED="true"
$env:REFINEMENT_ENABLED="true"
$env:MEMORY_ENABLED="true"
$env:RAG_ENABLED="true"
python -m src.rag.index
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Start Ollama with a local model that supports structured output. The index command downloads the embedding model on first use unless it is already cached. For a lighter setup omit requirements-rag.txt, leave RAG disabled and skip the index command. Start `python start_web.py` in a second activated terminal. Select Intelligent and the configured provider.

For Gemini set LLM_PROVIDER=gemini, LLM_MODEL and GEMINI_API_KEY on the server. Only set ALLOW_EXTERNAL_CONTEXT=true after reviewing [data sharing](docs/ARCHITECTURE.md). Captions, preferences, references and summaries can contain private information. The LLM receives text only. For local configuration copy [.env.example](.env.example) to .env and set SONIFIER_LOAD_ENV=true in the environment. Shell values take precedence. Keep secrets out of source control.

The [v2 API](docs/API.md) supports image analysis, supplied captions, follow-ups, evaluation and preference management. Sessions use a random key and expire in process memory. The dashboard never needs the provider key.

### Quick Start

**Generate music from an image (command line):**

```bash
python demo.py path/to/image.jpg --duration 10 --output result.wav
```

This prints the caption, detected mood and prompt, then saves the audio. Without `--output`, the file goes to `outputs/audio/`.

**Launch the web app** (two terminals):

```bash
python start_api.py     # API: http://localhost:8000  (docs at /docs)
python start_web.py     # UI:  http://localhost:8501
```

Upload an image, pick a duration, click **Generate Music**, then play the result.

**Use it from Python:**

```python
from src.models.sonifier import SemanticSonifier

with SemanticSonifier() as sonifier:
    result = sonifier.process_image("photo.jpg", duration=10)

print(result["caption"])       # what BLIP-2 saw
print(result["primary_mood"])  # top CLIP mood
print(result["prompt_used"])   # prompt sent to MusicGen
# result["audio_array"], result["sample_rate"] hold the audio
```

---

## 🔌 REST API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/process` | Upload a JPEG/PNG with an optional `duration` (1 to 30 s). Returns caption, mood, prompt and a `file_id` |
| `GET` | `/audio/{file_id}` | Download the generated WAV file |
| `GET` | `/health` | Health check |

```bash
curl -X POST "http://localhost:8000/process?duration=10" -F "image=@photo.jpg"
```

---

## ⚙️ Configuration

Defaults live in `utils/config.py`:

```python
class ModelConfig:
    blip2_model:    "Salesforce/blip2-opt-2.7b"
    clip_model:     "openai/clip-vit-base-patch32"
    musicgen_model: "facebook/musicgen-small"
    device:         "auto"
    torch_dtype:    "float16"
    mood_tags:      16 mood words (see above)

class AudioConfig:
    sample_rate:      32000
    default_duration: 10    # seconds
    max_duration:     30    # seconds
    output_format:    "wav"
```

The example `config_cpu.yaml` describes CPU settings. The launchers do not apply it automatically and the original BLIP wrapper still requests float16.

```yaml
models:
  device: "cpu"
  torch_dtype: "float32"

audio:
  default_duration: 8
  max_duration: 15
```

---

## 🧪 Example Prompts

These show the *kind* of prompt the system builds. The exact wording depends on the caption and mood scores.

### Example 1: Calm nature scene

| Stage | Result |
|---|---|
| Caption (BLIP-2) | `a mountain with a lake at sunset` |
| Mood (CLIP) | `peaceful`, with `serene` as a strong second |
| Prompt | `A peaceful piece of music for a mountain with a lake at sunset, with elements of serene, ambient pads and gentle flutes` |

### Example 2: Busy city at night

| Stage | Result |
|---|---|
| Caption (BLIP-2) | `a city street with cars at night` |
| Mood (CLIP) | `energetic` |
| Prompt | `A energetic piece of music for a city street with cars at night, electronic beats and synth bass` |

### Example 3: Smiling portrait

| Stage | Result |
|---|---|
| Caption (BLIP-2) | `a person smiling in a park` |
| Mood (CLIP) | `joyful` |
| Prompt | `A joyful piece of music for a person smiling in a park, upbeat acoustic guitar and light percussion` |

---

## Evaluation

Run `python -m src.evaluation.benchmark` for a reproducible rule-only baseline on 30 synthetic inputs. [Evaluation](docs/EVALUATION.md) describes the six strategies, metrics and human annotation format. The [offline run](docs/benchmarks/offline/summary.md) measured only the rule path on supplied text. See [hosted validation](docs/LIVE_VALIDATION.md) for live comparisons. Independent human ratings remain pending. [Implementation report](docs/IMPLEMENTATION_REPORT.md) records what was tested.

---

## 🛠️ Technologies Used

| Category | Library / Tool | Purpose |
|---|---|---|
| **Vision-Language** | [BLIP-2](https://huggingface.co/Salesforce/blip2-opt-2.7b) | Image captioning |
| **Vision-Language** | [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) | Zero-shot mood classification |
| **Audio Generation** | [MusicGen](https://huggingface.co/facebook/musicgen-small) | Text-to-music |
| **Framework** | [PyTorch](https://pytorch.org/) | Model inference |
| **Framework** | [Hugging Face Transformers](https://huggingface.co/docs/transformers) | Model loading and processing |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/) / Uvicorn | REST API |
| **Frontend** | [Streamlit](https://streamlit.io/) | Web interface |
| **Audio** | NumPy / SciPy / soundfile | Normalization and WAV export |
| **Images** | Pillow | Image loading |
| **Config** | PyYAML | Configuration files |

---

## Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -s -q tests
```

The offline suite intercepts SDK HTTP calls. FAISS and Streamlit checks skip if their optional libraries are unavailable. The original root test scripts may download models, write files or catch errors internally. Run them in a disposable working directory and inspect their output.

---

## 🌍 Use Cases

| Use Case | Description |
|---|---|
| ♿ **Accessibility** | Give visually impaired users an audio impression of an image's mood |
| 🎬 **Content Creation** | Generate background music for photos, slideshows and videos |
| 🎨 **Creative Art** | Turn paintings and photographs into soundscapes |
| 🧘 **Ambient Tools** | Create calming music from nature images |
| 🎓 **Education** | Demonstrate how vision-language and audio-generation models work together |

---

## ⚠️ Limitations

- **Mood is subjective.** People disagree about what music suits an image.
- **Fixed mood list.** CLIP can only choose from the 16 tags, and its softmax scores are relative, so a weak match can still look confident.
- **Bare mood words.** Tags like `"serene"` are used on their own, while descriptive phrases such as `"a photo that feels serene"` often work better with CLIP.
- **Keyword-based hints.** Instrument rules trigger on a small set of words, so many images get no hint.
- **Random output.** MusicGen uses sampling, so the same image gives different music each time.
- **Short clips and slow generation.** Clips are limited to 30 seconds, and generation is slow without a GPU.
- **Repeated mood wording.** The mood phrase currently appears twice in the final prompt. This is a known small bug.

---

## 🗺️ Roadmap

- [ ] Validate provider behavior on a held-out, independently annotated dataset
- [ ] Profile CPU and GPU memory during real inference and add multi-worker session storage

- [ ] Fix the repeated mood phrase in the final prompt
- [ ] Use descriptive phrases for CLIP mood tags
- [ ] Implement evaluation (CLAP score and a listener study)
- [ ] Learned mood-to-music mapping instead of hand-written rules
- [ ] Control over tempo and musical key
- [ ] Generate several candidates and pick the best by CLAP score
- [ ] Video input, with music that follows scene changes
- [ ] Docker container for one-command deployment

---

## 🤝 Contributing

Contributions are welcome:

1. **Fork** the repository
2. Create a **feature branch** (`git checkout -b feature/your-feature-name`)
3. **Commit** your changes (`git commit -m 'feat: add your feature'`)
4. **Push** to the branch (`git push origin feature/your-feature-name`)
5. Open a **Pull Request**

Please follow [PEP 8](https://peps.python.org/pep-0008/) and update this README if your change affects usage or architecture.

---

## 📄 License & Model Notice

The original project declares the MIT License. This checkout does not include a standalone LICENSE file.

BLIP-2, CLIP and MusicGen each have their own licenses. To my knowledge, MusicGen's released weights are for non-commercial use, so check each model card on Hugging Face before using this project commercially.

---

## 📬 Contact

**Kaushik Pindi**  
📧 [kaushikpindi@gmail.com](mailto:kaushikpindi@gmail.com) · 💼 [LinkedIn](https://linkedin.com/in/Kaushikpindi) · 🐙 [GitHub](https://github.com/kaushik6g)

---

<div align="center">

**Built with ❤️ at the intersection of vision and sound**

*Stop just looking at images. Start hearing them.*

</div>
