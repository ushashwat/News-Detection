"""Cross-platform setup script: creates .venv and installs pinned packages."""

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Create a virtual environment and install packages from requirements.txt."""
    root = Path(__file__).resolve().parent
    venv_dir = root / ".venv"

    print("Creating virtual environment in .venv...")
    subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)

    venv_python = (
        venv_dir / "Scripts" / "python.exe"
        if os.name == "nt"
        else venv_dir / "bin" / "python"
    )

    print("Installing dependencies from requirements.txt...")
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "--upgrade", "pip"],
        check=True,
    )
    subprocess.run(
        [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "-r",
            str(root / "requirements.txt"),
        ],
        check=True,
    )

    print("\nSetup complete.")
    print(f"Run pipeline: {venv_python} run.py")


if __name__ == "__main__":
    main()
