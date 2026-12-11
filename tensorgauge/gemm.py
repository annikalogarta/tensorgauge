"""Grouped GEMM built from repeated dot-add operations."""

from collections.abc import Callable, Sequence
from functools import partial

from . import bf16, mxfp4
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
    return _grouped_gemm(a, b, c_bits, group_size, 4, partial(operation, frac_bits=frac_bits))


def bf16_gemm(
    a: Matrix,
    b: Matrix,
    c_bits: Matrix | None = None,
    *,
    group_size: int,
    frac_bits: int | None,
) -> list[list[int]]:
    """Compute grouped BF16 FDA with binary32 C/output.

    frac_bits=None keeps exact terms within each group and uses the same
    binary32 rounding and feedback between groups.
    """
    _check_group_size(group_size)
    operation = bf16.exact_dot_add
    if frac_bits is not None:
        _check_frac_bits(frac_bits)
        operation = partial(bf16.dot_add, frac_bits=frac_bits)
    return _grouped_gemm(a, b, c_bits, group_size, 16, operation)


def _grouped_gemm(
    a: Matrix,
    b: Matrix,
    c_bits: Matrix | None,
    group_size: int,
    operand_bits: int,
    operation: Callable[[Sequence[int], Sequence[int], int], int],
) -> list[list[int]]:
    rows, reduction = _shape(a, "A", operand_bits)
    b_rows, columns = _shape(b, "B", operand_bits)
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
                acc = operation(padded_row[start:stop], b_column[start:stop], acc)
            result_row.append(acc)
        output.append(result_row)
    return output


def mxfp4_gemm(
    a_rows: Sequence[Sequence[mxfp4.MXFP4Block]],
    b_columns: Sequence[Sequence[mxfp4.MXFP4Block]],
    c_bits: Matrix | None = None,
    *,
    frac_bits: int | None,
) -> list[list[int]]:
    """Compute grouped MXFP4 FDA. A rows and B columns each hold ordered blocks.

    With frac_bits=None, retain all terms within each block before the same
    binary32 rounding and accumulator feedback used by the configured path.
    """
    operation = mxfp4.exact_dot_add
    if frac_bits is not None:
        _check_frac_bits(frac_bits)
        operation = partial(mxfp4.dot_add, frac_bits=frac_bits)

    if not a_rows or not a_rows[0] or not b_columns:
        raise ValueError("MXFP4 GEMM requires nonempty rows and columns of blocks")
    blocks = len(a_rows[0])
    if any(len(vector) != blocks for matrix in (a_rows, b_columns) for vector in matrix):
        raise ValueError("every MXFP4 row and column must have the same block count")
    if c_bits is not None and _shape(c_bits, "C", 32) != (len(a_rows), len(b_columns)):
        raise ValueError("C must match the output shape")

    result = []
    for i, row in enumerate(a_rows):
        result_row = []
        for j, column in enumerate(b_columns):
            acc = c_bits[i][j] if c_bits is not None else 0
            for a, b in zip(row, column):
                acc = operation(a, b, acc)
            result_row.append(acc)
        result.append(result_row)
    return result
