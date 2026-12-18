"""Copy the original VeriHyQ framework figure without regenerating the artwork."""
from pathlib import Path
from shutil import copyfile


if __name__ == "__main__":
    source = Path(__file__).resolve().parent / "figures" / "overview_of_verihyq.pdf"
    target = Path.cwd() / source.name
    if target.resolve() != source:
        copyfile(source, target)
