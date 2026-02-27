"""
Run grid search on RetailRocket dataset only.
Use this on Colab when running all three datasets together causes hangs.
"""
import sys

if __name__ == "__main__":
    # Force RetailRocket only; preserve --quick, --max-train if passed
    extra = [a for a in sys.argv[1:] if a not in ("--dataset", "uci", "amazon")]
    sys.argv = [sys.argv[0], "--dataset", "retailrocket"] + extra
    from main_colab import main
    main()
