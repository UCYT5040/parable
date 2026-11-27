from pathlib import Path
from typing import Annotated
from openrouter.operations import Embedding
import typer
from rich.console import Console
import os
from dotenv import load_dotenv
from typesafe_sdk import TypeSafeClient, Score, Choice
from openrouter import OpenRouter
from json import dump
import math

from parable.sentences import split_into_sentences

load_dotenv()

app = typer.Typer(help='Simple decision making & wisdom giving "AI"')
console = Console()

DEFAULT_INPUT_TEXT = Path.cwd() / "input" / "bible-kjv.txt"
JEV_MODEL = "jev-latest"
EMBEDDING_MODEL = "amazon/titan-embed-text-v2"
LOCAL_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
QUESTIONS = {
    "sentiment": Score(
        instructions="Is this text positive, negative, or neutral in sentiment?",
        criteria=["negative", "neutral", "positive"],
    ),
    "text_type": Choice(
        instructions="In a story, how is this text best described?",
        criteria={
            "instructions": "wisdom, dialogue, etc.",
            "actions": "physical choices",
            "consequences": "results or reactions of actions",
        },
    ),
}


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _select_tenth_percentile_indices(embeddings: list[list[float]]) -> list[int]:
    n = len(embeddings)
    if n == 0:
        return []
    if n <= 10:
        return list(range(n))

    dim = len(embeddings[0])
    centroid = [sum(emb[d] for emb in embeddings) / n for d in range(dim)]
    ranked_indices = sorted(
        range(n),
        key=lambda idx: _cosine_similarity(embeddings[idx], centroid),
    )

    selected: list[int] = []
    for p in range(10):
        pos = int(p * (n - 1) / 9)
        idx = ranked_indices[pos]
        if idx not in selected:
            selected.append(idx)
    return selected


@app.command("train")
def train(
    input_text: Annotated[
        Path,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ] = None,
    provider: Annotated[
        str,
        typer.Option(
            "--provider",
            help="Embedding provider to use: 'openrouter' or 'local'.",
        ),
    ] = "openrouter",
):
    if not input_text:
        input_text = DEFAULT_INPUT_TEXT
        print(input_text)
        if not input_text.exists():
            console.print(
                f"[yellow]Input text file was not provided, and the default input text file does not exist.[/yellow]"
            )
            # TODO: Prompt to download the default file from Project Gutenberg
            return

    text = input_text.read_text(encoding="utf-8")

    jev_endpoint = os.getenv("JEV_ENDPOINT")
    jev_api_key = os.getenv("JEV_API_KEY")

    if not jev_api_key:
        console.print(
            "[red]JEV_API_KEY environment variable is not set. Please set it in your .env file.[/red]"
        )
        return

    if provider not in ("openrouter", "local"):
        console.print("[red]Invalid --provider. Choose 'openrouter' or 'local'.[/red]")
        return

    typesafe = TypeSafeClient(api_key=jev_api_key, base_url=jev_endpoint)

    openrouter_client = None
    if provider == "openrouter":
        openrouter_endpoint = os.getenv("OPENROUTER_ENDPOINT")
        openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

        if not openrouter_api_key:
            console.print(
                "[red]OPENROUTER_API_KEY environment variable is not set. Please set it in your .env file.[/red]"
            )
            return

        openrouter_client = OpenRouter(
            api_key=openrouter_api_key, server_url=openrouter_endpoint
        )

    console.print(
        f"[yellow]This will be slow for now until async processing is implemented.[/yellow]"
    )

    sentences = split_into_sentences(text)
    original_total = len(sentences)
    sentences = list(set(sentences))
    total = len(sentences)
    step = max(1, total // 10)

    console.print(
        f"[cyan]Processing {total} unique sentences (removed {original_total - total} duplicates)"
    )

    if provider == "local":
        import onnxruntime as ort
        from fastembed import TextEmbedding

        ort.preload_dlls()
        local_model = TextEmbedding(
            model_name=LOCAL_EMBEDDING_MODEL,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        embeddings = []
        for i, emb in enumerate(local_model.embed(sentences), start=1):
            embeddings.append(emb.tolist())
            if i % step == 0 or i == total:
                console.print(f"[cyan]Embedded {i}/{total} sentences[/cyan]")
    else:
        embeddings = []
        for i, sentence in enumerate(sentences, start=1):
            embedding_response = openrouter_client.embeddings.generate(
                input=sentence, model=EMBEDDING_MODEL
            )
            embeddings.append(embedding_response.data[0].embedding)
            if i % step == 0 or i == total:
                console.print(f"[cyan]Embedded {i}/{total} sentences[/cyan]")

    sample_indices = _select_tenth_percentile_indices(embeddings)
    jev_samples: dict[int, tuple[str, str]] = {}
    for idx in sample_indices:
        result = typesafe.system_one(sentences[idx], QUESTIONS)
        jev_samples[idx] = (
            result.scores["sentiment"].score,
            result.choices["text_type"].choice,
        )

    classifications: dict[int, dict[str, object]] = {}

    for i, sentence in enumerate(sentences):
        emb = embeddings[i]
        if i in jev_samples:
            sentiment, text_type = jev_samples[i]
        else:
            best_idx = max(
                sample_indices,
                key=lambda idx: _cosine_similarity(emb, embeddings[idx]),
            )
            sentiment, text_type = jev_samples[best_idx]

        classifications[i] = {
            "embedding": emb,
            "sentiment": sentiment,
            "text_type": text_type,
            "sentence": sentence,
        }
        if (i + 1) % step == 0 or (i + 1) == total:
            console.print(f"[green]Classified {i + 1}/{total} sentences[/green]")

    with open("model.json", "w", encoding="utf-8") as f:
        dump(classifications, f, ensure_ascii=False)


def main():
    app()
