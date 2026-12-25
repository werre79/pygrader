import sys


def main():
    total = sum(int(line) for line in sys.stdin)
    print(total)
    if total < 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
