from pathlib import Path
from typing import Annotated
from openrouter.operations import Embedding
import typer
from rich.console import Console
from dotenv import load_dotenv
from parable.train import train_model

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

    train_model(text, console)


def main():
    app()
