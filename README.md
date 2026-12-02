# Parable

A very, very small machine learning model project. Available on Linux.

## Usage

A light model has been included already, trained on the King James Bible.

(if you are using the binary release, replace `uv run parable` with `parable`)

### Help

```bash
uv run parable --help
```

### Try a model

Input a phrase and see whether that phrase produced a positive or negative outcome, and get some wisdom.

```bash
uv run parable try "leave him alone"
```

Options:

```
--model / -m    <str>   Name of the light model to use (default: 'bible-kjv'). [default: bible-kjv]
```

### List available models

```bash
uv run parable models
```

### Train a new model

```bash
uv run parable train [input_text]
```

Options:

```
--model / -m        <str>   Name for the model (defaults to input filename stem, or 'bible-kjv').
--provider          <str>   Embedding provider to use: 'openrouter' or 'local'. [default: openrouter]
--heavy-only        <bool>  Only creates the heavy model
--destroy-heavy     <bool>  Deletes the heavy model once the light model is created.
--skip-heavy        <bool>  Attempts to use an existing heavy model if it exists.
```
