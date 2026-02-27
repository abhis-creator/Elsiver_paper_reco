"""
Run grid search on Amazon dataset only.
Use this on Colab when running all three datasets together causes hangs.
"""
import sys

if __name__ == "__main__":
    # Force Amazon only; preserve --quick, --max-train if passed
    extra = [a for a in sys.argv[1:] if a not in ("--dataset", "uci", "retailrocket")]
    sys.argv = [sys.argv[0], "--dataset", "amazon"] + extra
    from main_colab import main
    main()
