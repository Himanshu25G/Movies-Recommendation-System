import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

try:
    from .embedding_model import MiniLMEmbeddingModel
    from .movie_controller import MovieController
    from .movie_service import MovieService
except ImportError:
    from embedding_model import MiniLMEmbeddingModel
    from movie_controller import MovieController
    from movie_service import MovieService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_HTML = PROJECT_ROOT / "static" / "index.html"
MOVIES_JSON = PROJECT_ROOT / "data" / "movies.json"


class DemoApplication:
    @staticmethod
    def main(embedding_model=None):
        if embedding_model is None:
            embedding_model = MiniLMEmbeddingModel()

        json_mapper = json
        movieService = MovieService(embedding_model, json_mapper)
        movieService.initializeMovies()
        return MovieController(movieService)


def create_app(controller=None):
    state = {"controller": controller}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["controller"] is None:
            state["controller"] = DemoApplication.main()
        yield

    application = FastAPI(title="MovieMatch", lifespan=lifespan)

    def get_controller():
        if state["controller"] is None:
            state["controller"] = DemoApplication.main()
        return state["controller"]

    @application.get("/")
    def index():
        return FileResponse(INDEX_HTML)

    @application.get("/movies")
    def list_movies():
        with MOVIES_JSON.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    @application.get("/movies/search")
    def search(query: str = Query(..., min_length=1)):
        matches = get_controller().search(query)
        return [match.to_dict() for match in matches]

    @application.get("/movies/{title}/similar")
    def similar_movies(title: str):
        try:
            matches = get_controller().similarMovies(title)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return [match.to_dict() for match in matches]

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
