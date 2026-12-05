def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    a = matrix[0][0]
    b = matrix[0][1]
    c = matrix[1][0]
    d = matrix[1][1]
    sqrt_delta = (a ** 2 + d**2 - 2*a*d + 4*b*c) ** 0.5
    return [(a+d+sqrt_delta)/2, (a+d-sqrt_delta)/2]