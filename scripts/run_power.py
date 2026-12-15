"""Run the power and minimum-detectable-effect analysis."""
import _paths  # noqa: F401  (puts src/ and the repo root on sys.path)
from power.power import main


if __name__ == "__main__":
    raise SystemExit(main())
