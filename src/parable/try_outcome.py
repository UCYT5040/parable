from rich.console import Console
from parable.train import LIGHT_MODEL_DIR
from json import load


def sentence_similarity(sentence1: str, sentence2: str) -> float:
    # TODO: This algorithm sucks: we need a much better way. (but without using embeddings, that's no fun)
    words1 = set(sentence1.lower().split())
    words2 = set(sentence2.lower().split())
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    if not union:
        return 0.0
    return len(intersection) / len(union)


def try_outcome_inference(input: str, console: Console):
    with open(LIGHT_MODEL_DIR / "model.json", "r", encoding="utf-8") as f:
        light_model = load(f)

    most_similar_sentence = None
    most_similar_index = None
    highest_similarity = -1.0

    for i, sentence_data in enumerate(light_model):
        # Must not be a wisdom sentence
        if sentence_data["text_type"] != "instructions":
            similarity = sentence_similarity(input, sentence_data["sentence"])
            if similarity > highest_similarity:
                highest_similarity = similarity
                most_similar_sentence = sentence_data["sentence"]
                most_similar_index = i

    if most_similar_sentence is not None:
        console.print(f"[cyan]Most similar sentence:[/cyan] {most_similar_sentence}")
        console.print(f"[cyan]Similarity score:[/cyan] {highest_similarity:.4f}")
        console.print("[cyan]-----[/cyan]")
        console.print(f"[magenta]Outcome:[/magenta] {
            '[green]Positive[/green]' if light_model[most_similar_index]['sentiment'] >= 1 else '[red]Negative[/red]'
        }")

        console.print("[cyan]Finding wisdom for you...[/cyan]")

    i = most_similar_index + 1
    while True:
        if i >= len(light_model):
            i = 0

        if i == most_similar_index:
            console.print("[yellow]No wisdom found in the model.[/yellow]")
            break

        if light_model[i]["text_type"] == "instructions":
            console.print(f"[blue]Your wisdom:[/blue] {light_model[i]['sentence']}")
            break

        i += 1
