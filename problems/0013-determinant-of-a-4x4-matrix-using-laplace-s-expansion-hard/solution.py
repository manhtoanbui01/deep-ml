def determinant_4x4(matrix: list[list[int|float]]) -> float:
    # Your recursive implementation here
    determinant = 0
    if len(matrix) == 2:
        return matrix[0][0] * matrix[1][1] - matrix[1][0] * matrix[0][1]
    else:
        for i in range(len(matrix)):
            if i % 2 == 0:
                determinant += matrix[0][i] * determinant_4x4([row[0:i] + row[i+1:] for row in matrix[1:]])
            else:
                determinant -= matrix[0][i] * determinant_4x4([row[0:i] + row[i+1:] for row in matrix[1:]])
    return determinant