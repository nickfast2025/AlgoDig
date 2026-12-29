"""Approximate the logistic function on all signed Q4.12 inputs. Python 3.11+."""
import math
from bisect import bisect_right

X = 4096
Y = 65536
END = 8 * X


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def curvature_grid(n):
    # The local linear interpolation error is bounded by max(|f''|)*h^2/8.
    # Equalize the integrated sqrt(|f''|) with a fixed midpoint quadrature.
    # Only the mathematical function and the interval enter this construction.
    mass = [0.0]
    steps = 8192
    for i in range(steps):
        s = sigmoid((i + 0.5) * 8 / steps)
        mass.append(mass[-1] + math.sqrt(s * (1 - s) * (2 * s - 1)))
    knots = [0]
    for j in range(1, n):
        target = j * mass[-1] / n
        k = bisect_right(mass, target)
        offset = (target - mass[k - 1]) / (mass[k] - mass[k - 1])
        knots.append(round((k - 1 + offset) * END / steps))
    return knots + [END]


def evaluate(n, curved):
    assert END % n == 0
    xs = curvature_grid(n) if curved else [i * (END // n) for i in range(n + 1)]
    ys = [round(Y * sigmoid(x / X)) for x in xs]
    assert xs[0] == 0 and xs[-1] == END and all(a < b for a, b in zip(xs, xs[1:]))
    assert min(ys) >= Y // 2 and max(ys) < Y
    errors, previous = [], -1
    for q in range(-END, END):
        x = abs(q)
        i = bisect_right(xs, x) - 1 if curved else x // (END // n)
        i = min(i, n - 1)
        width = xs[i + 1] - xs[i]
        # Interpolate the unsigned half, round half-up, then reflect.
        y = ys[i] + ((ys[i+1] - ys[i]) * (x - xs[i]) + width // 2) // width
        y = Y - y if q < 0 else y
        assert previous <= y < Y
        previous = y
        errors.append(abs(y / Y - sigmoid(q / X)))
    # Accounting for an implementation with uint16 arrays, not Python memory.
    return (n+1) * (4 if curved else 2), max(errors), math.fsum(errors)/len(errors)


if __name__ == "__main__":
    print("grid       segments  table_bytes  max_abs_error  mean_abs_error")
    for segments, curved in [(16, False), (16, True), (32, False)]:
        size, worst, avg = evaluate(segments, curved)
        name = "curved" if curved else "uniform"
        print(f"{name:<10} {segments:>8} {size:>12} {worst:>14.9f} {avg:>15.9f}")
