from pathlib import Path
from typing import Annotated
import typer
from rich.console import Console
from dotenv import load_dotenv
from parable.train import (
    DEFAULT_MODEL_NAME,
    HEAVY_MODEL_DIR,
    LIGHT_MODEL_DIR,
    ensure_model_dirs,
    get_heavy_model_path,
    list_models,
    normalize_model_name,
    train_heavy_model,
    train_light_model,
)
from parable.try_outcome import try_outcome_inference

load_dotenv()

app = typer.Typer(help='Simple decision making & wisdom giving "AI"')
console = Console()

DEFAULT_INPUT_TEXT = Path.cwd() / "input" / f"{DEFAULT_MODEL_NAME}.txt"


@app.command("train")
def train(
    input_text: Annotated[
        Path | None,
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            resolve_path=True,
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help=f"Name for the model (defaults to input filename stem, or '{DEFAULT_MODEL_NAME}').",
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
    if model is not None:
        raw_model_name = model
    elif input_text is not None:
        raw_model_name = input_text.stem
    else:
        raw_model_name = DEFAULT_MODEL_NAME

    try:
        model_name = normalize_model_name(raw_model_name)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        return

    if skip_heavy:
        heavy_model_path = get_heavy_model_path(model_name)
        if not heavy_model_path.exists():
            console.print(
                f"[red]No existing heavy model found for '{model_name}' ({heavy_model_path}). Please provide an input text file to create one.[/red]"
            )
            return
    else:
        if input_text is None:
            input_text = DEFAULT_INPUT_TEXT
            print(input_text)
            if not input_text.exists():
                console.print(
                    "[yellow]Input text file was not provided, and the default input text file does not exist.[/yellow]"
                )
                # TODO: Prompt to download the default file from Project Gutenberg
                return

    ensure_model_dirs()

    if not skip_heavy:
        text = input_text.read_text(encoding="utf-8")

        if not train_heavy_model(text, provider, console, model_name=model_name):
            return

        console.print(f"[green]Heavy model '{model_name}' training complete.[/green]")

    if not heavy_only:
        if not train_light_model(console, model_name=model_name):
            return

        console.print(f"[green]Light model '{model_name}' training complete.[/green]")

        if destroy_heavy:
            get_heavy_model_path(model_name).unlink(missing_ok=True)

        if model_name == DEFAULT_MODEL_NAME:
            console.print(
                "[cyan]You may now use the 'try' command with the model.[/cyan]"
            )
        else:
            console.print(
                f"[cyan]You may now use the 'try' command with: parable try \"<input>\" --model {model_name}[/cyan]"
            )


@app.command("try")
def try_outcome(
    input: str,
    model: Annotated[
        str,
        typer.Option(
            "--model",
            "-m",
            help=f"Name of the light model to use (default: '{DEFAULT_MODEL_NAME}').",
        ),
    ] = DEFAULT_MODEL_NAME,
):
    try_outcome_inference(input, console, model_name=model)


@app.command("models")
def list_available_models():
    light_models = list_models(LIGHT_MODEL_DIR)
    heavy_models = list_models(HEAVY_MODEL_DIR)

    console.print("[cyan]Light models:[/cyan]")
    if light_models:
        for name in light_models:
            suffix = " [green](default)[/green]" if name == DEFAULT_MODEL_NAME else ""
            console.print(f"  - {name}{suffix}")
    else:
        console.print("  [yellow](none)[/yellow]")

    console.print("[cyan]Heavy models:[/cyan]")
    if heavy_models:
        for name in heavy_models:
            suffix = " [green](default)[/green]" if name == DEFAULT_MODEL_NAME else ""
            console.print(f"  - {name}{suffix}")
    else:
        console.print("  [yellow](none)[/yellow]")


def main():
    app()


if __name__ == "__main__":
    main()
