# MovieMatch — Semantic Movies Recommendation System

A semantic movie search and recommendation web app that lets you **search movies by meaning, not keywords**. Describe a plot, theme, or mood in natural language and MovieMatch embeds your query locally, compares it against stored movie description vectors using cosine similarity, and returns the closest matches.

---

## Features

- **Semantic Search (`GET /movies/search`)**: Search using plain English descriptions (e.g., *"someone alone far from Earth trying to survive"* or *"a student fighting academic pressure"*) and retrieve the top 3 matching films with cosine similarity scores.
- **Similar Movie Recommendations (`GET /movies/{title}/similar`)**: Click any movie in the catalog to inspect its details and find the top 3 most semantically similar titles.
- **Local Transformer Embeddings**: Runs `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings) locally using NumPy, `safetensors`, and `tokenizers` — no external LLM API key or PyTorch runtime required.
- **50-Movie Curated Catalog**: Covers **Hollywood**, **Bollywood**, and **International** cinema in `data/movies.json` with industry filters, clickable example query chips, similarity match bars, and TMDB poster imagery with SVG fallbacks.

---

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn
- **Embeddings & Math**: NumPy, `safetensors`, `tokenizers`, `huggingface-hub` (`sentence-transformers/all-MiniLM-L6-v2`)
- **Frontend**: Vanilla HTML, CSS, and JavaScript (`static/index.html`)

---

## Project Structure

```text
Movies-Recommendation-System/
├── data/
│   └── movies.json              # 50-movie catalog (title, description, year, industry, poster)
├── src/
│   ├── model/
│   │   ├── movie.py             # Movie entity with title, description, and embedding vector
│   │   ├── movie_data.py        # Raw movie record loaded from JSON
│   │   └── movie_match.py       # Search/recommendation result with similarity score
│   ├── demo_application.py      # FastAPI app, routes, and Uvicorn entrypoint
│   ├── embedding_model.py       # NumPy inference for all-MiniLM-L6-v2
│   ├── movie_controller.py      # Controller delegating search and similar-movie requests
│   └── movie_service.py         # Embedding initialization, cosine similarity, and top-k ranking
├── static/
│   └── index.html               # Single-page UI served at /
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
└── README.md
```

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Himanshu25G/Movies-Recommendation-System.git
cd Movies-Recommendation-System
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
python src/demo_application.py
```

On first launch, `MiniLMEmbeddingModel` loads `sentence-transformers/all-MiniLM-L6-v2` from your local Hugging Face cache (or downloads it automatically if not yet cached) and computes embeddings for all 50 movies in `data/movies.json`.

Once the server is running, open **http://127.0.0.1:8000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the MovieMatch web interface (`static/index.html`). |
| `GET` | `/movies` | Returns the full movie catalog from `data/movies.json`. |
| `GET` | `/movies/search?query=<text>` | Embeds `query` and returns the top 3 semantically matching movies. |
| `GET` | `/movies/{title}/similar` | Returns the top 3 movies most similar to `{title}` (or `404` if not found). |

### Example Response (`/movies/search?query=a%20student%20fighting%20academic%20pressure`)

```json
[
  {
    "title": "3 Idiots",
    "description": "Three engineering students navigate academic pressure, friendship and expectations while questioning a rigid education system.",
    "similarity": 0.5769
  },
  {
    "title": "Taare Zameen Par",
    "description": "A misunderstood child struggling with dyslexia finds confidence after a compassionate teacher recognizes his creativity.",
    "similarity": 0.2993
  },
  {
    "title": "The Pursuit of Happyness",
    "description": "A struggling father faces poverty and homelessness while trying to build a better future for himself and his young son.",
    "similarity": 0.2438
  }
]
```

---

## How It Works

1. **Startup Indexing**: `MovieService.initializeMovies()` reads `data/movies.json` and passes each movie's description through `MiniLMEmbeddingModel.embed()` (tokenization → 6-layer MiniLM transformer → attention-masked mean pooling → L2 normalization).
2. **Semantic Search**: User queries are embedded into the same 384-dimensional vector space and scored against all movie vectors using cosine similarity ($\frac{a \cdot b}{\|a\|\|b\|}$).
3. **Item-to-Item Recommendations**: Selecting a movie compares its cached embedding against every other movie in the catalog and returns the highest-scoring neighbors.

---

## License

Licensed under the [MIT License](LICENSE).
