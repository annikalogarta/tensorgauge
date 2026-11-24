"""Grouped GEMM built from repeated FP4DotAdd operations."""

from collections.abc import Sequence

from .fp4 import _check_bits, _check_frac_bits, _check_group_size, dot_add, separated_dot_add


Matrix = Sequence[Sequence[int]]
_OPERATIONS = {"fda": dot_add, "sda": separated_dot_add}


def _operation(architecture: str):
    try:
        return _OPERATIONS[architecture]
    except KeyError:
        raise ValueError("architecture must be 'fda' or 'sda'") from None


def _shape(matrix: Matrix, name: str, width: int) -> tuple[int, int]:
    if len(matrix) == 0 or len(matrix[0]) == 0:
        raise ValueError(f"{name} must be nonempty")
    columns = len(matrix[0])
    for row in matrix:
        if len(row) != columns:
            raise ValueError(f"{name} must be rectangular")
        for value in row:
            _check_bits(value, width, f"{name} entry")
    return len(matrix), columns


def gemm(
    a: Matrix,
    b: Matrix,
    c_bits: Matrix | None = None,
    *,
    group_size: int,
    frac_bits: int,
    architecture: str = "fda",
) -> list[list[int]]:
    """Compute D = AB + C on E2M1 codes, returning a matrix of binary32 bits.

    Process contiguous groups in increasing reduction order. The last group
    is zero-padded. Feed each rounded result back as C for the next group.
    """
    operation = _operation(architecture)
    _check_group_size(group_size)
    _check_frac_bits(frac_bits)
    rows, reduction = _shape(a, "A", 4)
    b_rows, columns = _shape(b, "B", 4)
    if reduction != b_rows:
        raise ValueError("A columns must equal B rows")
    if c_bits is not None and _shape(c_bits, "C", 32) != (rows, columns):
        raise ValueError("C must match the output shape")

    padding = (0,) * ((-reduction) % group_size)
    b_columns = [column + padding for column in zip(*b)]
    output = []
    for row_index, a_row in enumerate(a):
        padded_row = tuple(a_row) + padding
        result_row = []
        for column_index, b_column in enumerate(b_columns):
            acc = c_bits[row_index][column_index] if c_bits is not None else 0
            for start in range(0, reduction, group_size):
                stop = start + group_size
                acc = operation(padded_row[start:stop], b_column[start:stop], acc, frac_bits=frac_bits)
            result_row.append(acc)
        output.append(result_row)
    return output
