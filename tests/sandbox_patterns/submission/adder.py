"""A console program with arguments: ``python adder.py 2 3``."""
import sys

if len(sys.argv) < 2:
    sys.exit("usage: adder.py NUMBER ...")
print(sum(map(int, sys.argv[1:])))
