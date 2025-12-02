"""
Matrix Determinant Calculator using PARCS-Python
================================================
This solver computes the determinant of a matrix using parallel processing
with the PARCS (PARallel Computing System) framework.

Algorithm: Laplace Expansion (Cofactor Expansion) with parallel computation
of cofactors distributed among workers.

For an NxN matrix, the determinant is calculated by:
1. For small matrices (N <= 2): compute directly
2. For larger matrices: expand along the first row, computing each cofactor
   in parallel across available workers

Author: Created for PARCS-Python demonstration
"""

from Pyro4 import expose


class Solver:
    """
    PARCS-Python Solver for Matrix Determinant calculation.
    
    The computation is parallelized by distributing cofactor calculations
    among available workers.
    """
    
    def __init__(self, workers=None, input_file_name=None, output_file_name=None):
        """
        Initialize the solver with workers and file paths.
        
        Args:
            workers: List of worker instances for parallel computation
            input_file_name: Path to input file containing the matrix
            output_file_name: Path to output file for the result
        """
        self.input_file_name = input_file_name
        self.output_file_name = output_file_name
        self.workers = workers
        print("Matrix Determinant Solver Initialized")

    def solve(self):
        """
        Main solve method - reads matrix, computes determinant in parallel,
        writes result.
        """
        print("Job Started")
        print("Workers: %d" % len(self.workers))
        
        # Read the matrix from input file
        matrix = self.read_input()
        n = len(matrix)
        
        print("Matrix size: %dx%d" % (n, n))
        
        # Validate matrix is square
        for row in matrix:
            if len(row) != n:
                raise ValueError("Matrix must be square!")
        
        # Calculate determinant
        if n == 0:
            determinant = 1.0
        elif n == 1:
            determinant = matrix[0][0]
        elif n == 2:
            determinant = Solver.det_2x2(matrix)
        else:
            determinant = self.parallel_determinant(matrix)
        
        # Write result to output file
        self.write_output(determinant)
        print("Job Completed. Determinant = %.10f" % determinant)

    def parallel_determinant(self, matrix):
        """
        Calculate determinant using parallel Laplace expansion.
        
        Distributes cofactor calculations among available workers.
        
        Args:
            matrix: 2D list representing the square matrix
            
        Returns:
            float: The determinant value
        """
        n = len(matrix)
        
        # Convert matrix to string format for serialization
        matrix_str = Solver.matrix_to_string(matrix)
        
        # Distribute work among workers
        # Each worker computes cofactors for a subset of columns
        num_workers = len(self.workers)
        
        # Create tasks: each task is (column_index, sign, element)
        tasks = []
        for j in range(n):
            sign = (-1) ** j
            element = matrix[0][j]
            if element != 0:  # Skip zero elements (optimization)
                tasks.append((j, sign, element))
        
        if not tasks:
            return 0.0
        
        # Distribute tasks among workers
        worker_tasks = [[] for _ in range(num_workers)]
        for i, task in enumerate(tasks):
            worker_idx = i % num_workers
            worker_tasks[worker_idx].append(task)
        
        # Send work to each worker
        async_results = []
        for i, worker in enumerate(self.workers):
            if worker_tasks[i]:  # Only send if there are tasks
                result = worker.compute_cofactors(matrix_str, worker_tasks[i])
                async_results.append(result)
        
        # Collect results and sum
        determinant = 0.0
        for result in async_results:
            partial_sum = result.value
            determinant += partial_sum
        
        return determinant

    @staticmethod
    @expose
    def compute_cofactors(matrix_str, tasks):
        """
        Worker method: Compute sum of cofactor contributions.
        
        This method is executed on worker nodes.
        
        Args:
            matrix_str: String representation of the matrix
            tasks: List of (column_index, sign, element) tuples
            
        Returns:
            float: Sum of (sign * element * minor_det) for assigned tasks
        """
        matrix = Solver.string_to_matrix(matrix_str)
        n = len(matrix)
        
        partial_sum = 0.0
        for col_idx, sign, element in tasks:
            # Get minor matrix (exclude row 0 and column col_idx)
            minor = Solver.get_minor(matrix, 0, col_idx)
            # Calculate determinant of minor
            minor_det = Solver.sequential_determinant(minor)
            # Add contribution to sum
            partial_sum += sign * element * minor_det
        
        return partial_sum

    @staticmethod
    @expose
    def sequential_determinant(matrix):
        """
        Calculate determinant sequentially using Laplace expansion.
        Used for smaller submatrices or when parallelization overhead
        is not worth it.
        
        Args:
            matrix: 2D list representing the square matrix
            
        Returns:
            float: The determinant value
        """
        n = len(matrix)
        
        # Base cases
        if n == 0:
            return 1.0
        if n == 1:
            return float(matrix[0][0])
        if n == 2:
            return Solver.det_2x2(matrix)
        
        # For larger matrices, use LU decomposition for efficiency
        # This avoids the exponential complexity of cofactor expansion
        return Solver.lu_determinant(matrix)

    @staticmethod
    @expose
    def lu_determinant(matrix):
        """
        Calculate determinant using LU decomposition (Gaussian elimination).
        More efficient than cofactor expansion for larger matrices.
        
        Time complexity: O(n^3)
        
        Args:
            matrix: 2D list representing the square matrix
            
        Returns:
            float: The determinant value
        """
        n = len(matrix)
        
        # Create a copy to avoid modifying original
        mat = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
        
        det = 1.0
        
        for i in range(n):
            # Find pivot
            max_row = i
            for k in range(i + 1, n):
                if abs(mat[k][i]) > abs(mat[max_row][i]):
                    max_row = k
            
            # Swap rows if necessary
            if max_row != i:
                mat[i], mat[max_row] = mat[max_row], mat[i]
                det *= -1  # Row swap changes sign
            
            # Check for zero pivot (singular matrix)
            if abs(mat[i][i]) < 1e-10:
                return 0.0
            
            det *= mat[i][i]
            
            # Eliminate column
            for k in range(i + 1, n):
                factor = mat[k][i] / mat[i][i]
                for j in range(i, n):
                    mat[k][j] -= factor * mat[i][j]
        
        return det

    @staticmethod
    @expose
    def det_2x2(matrix):
        """
        Calculate determinant of 2x2 matrix directly.
        
        Args:
            matrix: 2x2 list
            
        Returns:
            float: a*d - b*c
        """
        return float(matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0])

    @staticmethod
    @expose
    def get_minor(matrix, row, col):
        """
        Get minor matrix by excluding specified row and column.
        
        Args:
            matrix: Original matrix
            row: Row index to exclude
            col: Column index to exclude
            
        Returns:
            list: Minor matrix
        """
        n = len(matrix)
        minor = []
        for i in range(n):
            if i == row:
                continue
            minor_row = []
            for j in range(n):
                if j == col:
                    continue
                minor_row.append(matrix[i][j])
            minor.append(minor_row)
        return minor

    @staticmethod
    @expose
    def matrix_to_string(matrix):
        """
        Serialize matrix to string for transmission to workers.
        
        Format: rows separated by ';', elements separated by ','
        
        Args:
            matrix: 2D list
            
        Returns:
            str: Serialized matrix string
        """
        rows = []
        for row in matrix:
            rows.append(','.join(str(x) for x in row))
        return ';'.join(rows)

    @staticmethod
    @expose
    def string_to_matrix(matrix_str):
        """
        Deserialize matrix from string.
        
        Args:
            matrix_str: Serialized matrix string
            
        Returns:
            list: 2D list (matrix)
        """
        if not matrix_str:
            return []
        rows = matrix_str.split(';')
        matrix = []
        for row_str in rows:
            if row_str:
                row = [float(x) for x in row_str.split(',')]
                matrix.append(row)
        return matrix

    def read_input(self):
        """
        Read matrix from input file.
        
        Expected format:
        - First line: N (matrix dimension)
        - Next N lines: N space-separated numbers per line
        
        Returns:
            list: 2D list representing the matrix
        """
        matrix = []
        with open(self.input_file_name, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
            
            # First line is the dimension
            n = int(lines[0])
            
            # Read matrix rows
            for i in range(1, n + 1):
                if i < len(lines):
                    row = [float(x) for x in lines[i].split()]
                    matrix.append(row)
                else:
                    raise ValueError("Not enough rows in input file")
        
        return matrix

    def write_output(self, determinant):
        """
        Write result to output file.
        
        Args:
            determinant: The computed determinant value
        """
        with open(self.output_file_name, 'w') as f:
            f.write("Matrix Determinant Result\n")
            f.write("=" * 30 + "\n")
            f.write("Determinant: %.10f\n" % determinant)
            
            # Also show integer if it's close to an integer
            if abs(determinant - round(determinant)) < 1e-6:
                f.write("Determinant (integer): %d\n" % round(determinant))
        
        print("Output written to %s" % self.output_file_name)