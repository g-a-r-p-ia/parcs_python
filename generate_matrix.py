"""
Input File Generator for Matrix Determinant Solver
===================================================
Generates random matrices of specified size for testing.

Usage:
    python generate_input.py <size> [output_file] [--seed SEED]
    
Examples:
    python generate_input.py 3                    # Creates input_3x3.txt
    python generate_input.py 10 large_matrix.txt  # Creates large_matrix.txt
    python generate_input.py 5 --seed 42          # Reproducible random matrix
"""

import sys
import random
import argparse


def generate_matrix(size, min_val=-10, max_val=10, integer=True):
    """
    Generate a random matrix.
    
    Args:
        size: Matrix dimension (NxN)
        min_val: Minimum value for elements
        max_val: Maximum value for elements
        integer: If True, use integers; otherwise use floats
        
    Returns:
        2D list representing the matrix
    """
    matrix = []
    for i in range(size):
        row = []
        for j in range(size):
            if integer:
                val = random.randint(min_val, max_val)
            else:
                val = round(random.uniform(min_val, max_val), 2)
            row.append(val)
        matrix.append(row)
    return matrix


def write_input_file(filename, matrix):
    """
    Write matrix to input file in PARCS format.
    
    Args:
        filename: Output file path
        matrix: 2D list representing the matrix
    """
    n = len(matrix)
    with open(filename, 'w') as f:
        f.write(f"{n}\n")
        for row in matrix:
            f.write(" ".join(str(x) for x in row) + "\n")
    print(f"Created: {filename}")
    print(f"Matrix size: {n}x{n}")


def print_matrix(matrix):
    """Print matrix in a readable format."""
    n = len(matrix)
    print(f"\nGenerated {n}x{n} matrix:")
    for row in matrix:
        print("  " + " ".join(f"{x:6}" if isinstance(x, int) else f"{x:8.2f}" for x in row))


def calculate_determinant(matrix):
    """
    Calculate determinant using LU decomposition.
    For verification purposes.
    """
    n = len(matrix)
    
    if n == 0:
        return 1.0
    if n == 1:
        return float(matrix[0][0])
    if n == 2:
        return float(matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0])
    
    # LU decomposition
    mat = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    det = 1.0
    
    for i in range(n):
        max_row = i
        for k in range(i + 1, n):
            if abs(mat[k][i]) > abs(mat[max_row][i]):
                max_row = k
        
        if max_row != i:
            mat[i], mat[max_row] = mat[max_row], mat[i]
            det *= -1
        
        if abs(mat[i][i]) < 1e-10:
            return 0.0
        
        det *= mat[i][i]
        
        for k in range(i + 1, n):
            factor = mat[k][i] / mat[i][i]
            for j in range(i, n):
                mat[k][j] -= factor * mat[i][j]
    
    return det


def main():
    parser = argparse.ArgumentParser(
        description='Generate random matrices for PARCS-Python determinant solver'
    )
    parser.add_argument('size', type=int, help='Matrix dimension (NxN)')
    parser.add_argument('output', nargs='?', default=None, 
                        help='Output filename (default: input_NxN.txt)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed for reproducibility')
    parser.add_argument('--min', type=int, default=-10,
                        help='Minimum element value (default: -10)')
    parser.add_argument('--max', type=int, default=10,
                        help='Maximum element value (default: 10)')
    parser.add_argument('--float', action='store_true',
                        help='Use floating point numbers instead of integers')
    parser.add_argument('--show', action='store_true',
                        help='Print the matrix to console')
    
    args = parser.parse_args()
    
    # Set seed if provided
    if args.seed is not None:
        random.seed(args.seed)
        print(f"Using random seed: {args.seed}")
    
    # Generate default filename if not provided
    if args.output is None:
        args.output = f"input_{args.size}x{args.size}.txt"
    
    # Generate and save matrix
    matrix = generate_matrix(
        args.size, 
        min_val=args.min, 
        max_val=args.max, 
        integer=not args.float
    )
    
    write_input_file(args.output, matrix)
    
    if args.show or args.size <= 6:
        print_matrix(matrix)
    
    # Calculate and show expected determinant
    det = calculate_determinant(matrix)
    print(f"\nExpected determinant: {det:.10f}")
    if abs(det - round(det)) < 1e-6:
        print(f"Expected determinant (integer): {round(det)}")


if __name__ == "__main__":
    main()