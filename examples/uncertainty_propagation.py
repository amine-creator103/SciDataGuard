"""Estimate power and its standard uncertainty for independent voltage and current."""

from scidataguard import propagate


def main() -> None:
    # (10 V)(2 A) = 20 W. hypot(2*0.1, 10*0.05) = sqrt(0.29) W.
    result = propagate("product", 10, 0.1, 2, 0.05)
    print(f"{result.value.item():.3f} W, standard uncertainty {result.uncertainty.item():.3f} W")


if __name__ == "__main__":
    main()
