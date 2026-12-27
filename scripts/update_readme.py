"""Copy the summary files in results/ into README.md between their markers."""

from pathlib import Path

from finreason.report import fill_markers


def _body(path: Path) -> str:
    """The results file with its title demoted to a README sub-heading."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join("##" + line if line.startswith("# ") else line for line in lines).strip() + "\n"


def main() -> None:
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    sources = (
        ("preliminary", Path("results/model_choice.md")),
        ("results", Path("results/summary.md")),
        ("tatqa", Path("results/tatqa.md")),
        ("inference", Path("results/inference.md")),
    )
    for name, path in sources:
        if path.exists():
            text = fill_markers(text, name, _body(path))
            print(f"filled {name} from {path}")
    readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
