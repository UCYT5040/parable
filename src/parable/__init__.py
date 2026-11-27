from pathlib import Path
from typing import Annotated
from openrouter.operations import Embedding
import typer
from rich.console import Console
from dotenv import load_dotenv
from parable.train import (
    train_heavy_model,
    train_light_model,
    LIGHT_MODEL_DIR,
    HEAVY_MODEL_DIR,
    ensure_model_dirs,
)
from parable.try_outcome import try_outcome_inference

load_dotenv()

app = typer.Typer(help='Simple decision making & wisdom giving "AI"')
console = Console()

DEFAULT_INPUT_TEXT = Path.cwd() / "input" / "bible-kjv.txt"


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
    heavy_only: Annotated[
        bool, typer.Option("--heavy-only", help="Only creates the heavy model")
    ] = False,
    destroy_heavy: Annotated[
        bool,
        typer.Option(
            "--destroy-heavy",
            help="Deletes the heavy model once the light model is created.",
        ),
    ] = False,
    skip_heavy: Annotated[
        bool,
        typer.Option(
            "--skip-heavy", help="Attempts to use an existing heavy model if it exists."
        ),
    ] = False,
):
    if skip_heavy:
        input_text = None
    if not input_text:
        if skip_heavy:
            if not (HEAVY_MODEL_DIR / "model.json").exists():
                console.print(
                    f"[red]No existing heavy model found. Please provide an input text file to create one.[/red]"
                )
                return
        else:
            input_text = DEFAULT_INPUT_TEXT
            print(input_text)
            if not input_text.exists():
                console.print(
                    f"[yellow]Input text file was not provided, and the default input text file does not exist.[/yellow]"
                )
                # TODO: Prompt to download the default file from Project Gutenberg
                return

    ensure_model_dirs()

    if not skip_heavy:
        text = input_text.read_text(encoding="utf-8")

        train_heavy_model(text, provider, console)

    console.print("[green]Heavy model training complete.[/green]")

    if not heavy_only:
        train_light_model(console)

    console.print("[green]Light model training complete.[/green]")

    console.print("[cyan]You may now use the 'try' command with the model.[/cyan]")


@app.command("try")
def try_outcome(input: str):
    try_outcome_inference(input, console)


def main():
    app()
