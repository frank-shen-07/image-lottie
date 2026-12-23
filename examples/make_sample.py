import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image_lottie.sample import main

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample")
